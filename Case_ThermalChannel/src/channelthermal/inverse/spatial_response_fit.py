"""Fit a differentiable edit response on original TRAIN sibling actions only."""

from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from honf_inverse_core.assembly.multiregion_fit import fit_multiregion, resolved_configuration
from honf_inverse_core.assembly.multiregion_recording import recording_definitions, plot_and_link
from honf_inverse_core.assembly.response_fit import CONFIG_PATH
from honf_inverse_core.assembly.spatial_response import EditPotential, paired_errors
from honf_runtime.reproducibility import seed_all

from .inventory_encoding import CAPACITY
from .spatial_bank import load_authority, read_native_train
from .spatial_conditions import XY, legacy_functional
from .spatial_response_pairs import build_pairs


SCHEMA = "honf_paired_edit_response_v1"
PAIRED = "Paired_Field_Contrast"
POINTWISE = "Paired_Field_Changes"
FACTORS = (0, 1, 2, 4)
DIMENSIONS = dict(coordinates=2, attributes=1, controls=1, channels=len(FACTORS), width=32)
ORIGIN = np.array([6., 3.])
PATCH = 64


def model_inputs(members, reynolds):
    values = np.asarray(members, dtype=float).copy()
    values[..., :2] -= ORIGIN
    values[..., 2] = (values[..., 2] - 1.25) / .75
    return values, (np.asarray(reynolds, dtype=float).reshape(-1, 1) - 100.) / 80.


class SiblingResponses:
    """One indexed pair per source visit. Only the training stream advances."""

    def __init__(self, bank, seed, device):
        inventory = json.loads((bank / "inventory.json").read_text())
        self.scales = json.loads((bank / "scales.json").read_text())
        membership, sources, edits, begin, end, _ = load_authority(inventory["authority"])
        fields, valid, _ = read_native_train(membership, sources, begin, end)
        pairs, summary = build_pairs(sources, begin, end, fields, valid, self.scales)
        self.monitor = np.flatnonzero([s["monitor"] for s in sources])
        self.size_by_source = np.array([len(options) for options in pairs])
        self.offset = self.size_by_source.cumsum() - self.size_by_source
        table = np.concatenate(pairs)
        owners = np.repeat(np.arange(len(sources)), self.size_by_source)
        actions = table[:, :2]
        if (not self.size_by_source.all() or table.shape[1] != 2 + 2 * PATCH
                or not np.all(begin[actions] == owners[:, None])):
            raise ValueError("Expected one or more same-source edit pairs per original TRAIN source")
        outlet = legacy_functional("flow").terms
        if not all(t.factors == (0,) and t.weight == outlet[0].weight for t in outlet):
            raise ValueError("Expected the original equally weighted outlet")
        section = np.array([t.site for t in outlet])
        self.normalization = {
            "mean": [self.scales["field_mean"][k] for k in FACTORS],
            "std": [self.scales["field_std"][k] for k in FACTORS],
            "factors": list(FACTORS), "origin": ORIGIN.tolist(),
            "section_scale": float(self.scales["operations"]["flow"]),
            "section_length": float(sum(t.weight for t in outlet)),
        }
        self.provider = {
            "source_order": membership["train_case_ids"], "exposed_fit": self.monitor.tolist(),
            "edit_ids": [e["edit_id"] for e in edits], "pair_summary": summary,
            "sampler": "Uniform index per source in its paired table, independent of source order",
            "paired_table_sha256": sha256(table.tobytes()).hexdigest(),
            "sizes": self.size_by_source.tolist(), "section_sites": section.tolist(),
        }
        layouts = np.zeros((len(sources), CAPACITY, 3))
        present = np.zeros(layouts.shape[:-1], bool)
        for i, source in enumerate(sources):
            count = len(source["members"])
            layouts[i, :count] = source["members"]
            present[i, :count] = True
        layouts, controls = model_inputs(layouts, [s["reynolds"] for s in sources])

        def tensor(value, dtype=torch.float32):
            return torch.as_tensor(value, device=device, dtype=dtype)

        self.layouts, self.controls, self.present = tensor(layouts), tensor(controls), tensor(present, torch.bool)
        self.locations = tensor(XY - ORIGIN)
        self.section = tensor(section, torch.long)
        self.targets = tensor((fields[..., FACTORS] - self.normalization["mean"]) / self.normalization["std"])
        self.ids = tensor(np.column_stack((owners, end[actions])), torch.long)
        self.sites = tensor(table[:, 2:], torch.long)
        # Neither masked factors nor occluded sites may enter a numerator or denominator.
        allowed = valid[..., FACTORS].all(-1)
        if not allowed[:, section].all():
            raise ValueError("Missing factor on the original section")
        for i in range(0, len(table), 4096):
            part = slice(i, i + 4096)
            current = np.column_stack((owners[part], end[actions[part]]))
            if not allowed[current[:, :, None], table[part, None, 2:]].all():
                raise ValueError("Invalid paired support")
        self.rng = np.random.default_rng([20261220, seed])
        self.fixed = np.random.default_rng(19091).integers(self.size_by_source) + self.offset

    def state_dict(self):
        return {"pair_rng": self.rng.bit_generator.state}

    def load_state_dict(self, state):
        self.rng.bit_generator.state = state["pair_rng"]

    def size(self, split):
        return {"training": len(self.offset), "monitoring": len(self.monitor), "training_diagnostic": 0}[split]

    def batch(self, split, indices, *, epoch, device):
        i = indices.numpy()
        if split == "training":
            selected = self.offset[i] + self.rng.integers(self.size_by_source[i])
        else:
            selected = self.fixed[self.monitor[i]]
        index = torch.as_tensor(selected, device=device)
        ids = self.ids[index]
        sites = torch.cat((self.sites[index], self.section.expand(len(i), -1)), 1)
        values = self.targets[ids[:, :, None], sites[:, None, :]]
        return (self.layouts[ids], self.present[ids], self.controls[ids], self.locations[sites], values,
                self.normalization)


def objective(model, batch):
    members, present, controls, sites, values, stats = batch
    points = sites[:, None].expand(-1, members.size(1), -1, -1).flatten(0, 1)
    prediction = model(members.flatten(0, 1), present.flatten(0, 1), controls.flatten(0, 1), points)
    level, change, contrast, interaction = paired_errors(prediction.view_as(values), values, PATCH)
    section = change[:, :, 2 * PATCH:, 0].mean(-1)
    section = section * (stats["std"][0] * stats["section_length"] / stats["section_scale"])
    terms = dict(level=level, change=change, section=section, location=contrast, interaction=interaction)
    eligible = torch.ones(len(values), device=values.device, dtype=torch.bool)
    return {name: (value.square().flatten(1).mean(1), eligible) for name, value in terms.items()}


def train(bank, run, seed, configuration, device, *, resume=False, technical=False, stop_after=None):
    started = perf_counter()
    seed_all(seed)
    data = SiblingResponses(bank, seed, device)
    model = EditPotential(**DIMENSIONS).to(device)
    cfg = resolved_configuration(configuration=configuration, seed=seed, bank=bank, dimensions=DIMENSIONS,
                                 parents=[], technical=technical, recipe="paired_spatial_response_v1")
    cfg.update(batch_size=39, technical_limit=20, review_epochs=[100, 500, 1000])
    cfg["schedule"].update(peak_lr=0.002, final_lr=0.0001)
    contrast = float(configuration == PAIRED)
    terms = [("level", .5), ("change", 1.), ("section", .04),
             ("location", .5 * contrast), ("interaction", .25 * contrast)]
    definitions = recording_definitions(terms)
    definitions["selection"] = "Fixed raw epoch 1000. Exposed TRAIN monitor best is diagnostic only."
    definitions["validation_reduction"] = "Fixed paired TRAIN draws on 35 exposed starts. Same reduction as training."
    meanings = dict(level="Squared standardized field level error across three layouts",
                    change="Squared standardized increment error for both outgoing actions",
                    section="Squared error of section flow changes divided by squared TRAIN flow scale",
                    location="Squared error of each action's standardized left minus right patch response",
                    interaction="Squared error in the difference of the two actions' location contrasts")
    for key in ("training_columns", "validation_columns"):
        for column in definitions[key]:
            if column["name"] in meanings:
                column["meaning"] = meanings[column["name"]]
            elif column["name"] == "partition":
                column["meaning"] = "Fixed exposed TRAIN sibling pairs"
    return fit_multiregion(model, objective, data, terms=terms, config=cfg, run=run,
                            stop_after=stop_after, resume=resume, process_started=started,
                            definitions=definitions, checkpoint_schema=SCHEMA, disable_progress=True,
                            plotter=partial(plot_and_link, exposed_fit=True, monitor_label="Fixed FIT pairs"))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--seed", choices=(0, 1, 2), type=int)
    parser.add_argument("--configuration", choices=(PAIRED, POINTWISE))
    parser.add_argument("--device", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--technical", action="store_true", default=None)
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    supplied = dict(bank=str(args.bank.resolve()) if args.bank else None, configuration=args.configuration,
                    technical=args.technical, seed=args.seed)
    if args.resume:
        saved = json.loads((args.run / CONFIG_PATH).read_text())
        for key, value in supplied.items():
            if value is not None and value != saved[key]:
                parser.error(f"Changed resume parameter {key}")
        supplied = {key: saved[key] for key in supplied}
    elif any(supplied[k] is None for k in ("bank", "configuration", "seed")):
        parser.error("Supply the bank, configuration and seed for a fresh run")
    if supplied["technical"] and not args.stop_after:
        parser.error("A technical run needs an explicit stop epoch")
    torch.use_deterministic_algorithms(True)
    result = train(Path(supplied["bank"]), args.run, supplied["seed"], supplied["configuration"],
                   torch.device(args.device), resume=args.resume, technical=bool(supplied["technical"]),
                   stop_after=args.stop_after)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
