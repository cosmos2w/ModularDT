"""Matched fixed-family sampling of complete Thermal edit records."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from honf_inverse_core.assembly.inventory_network import CONFIGURATIONS
from honf_inverse_core.assembly.inventory_paths import centered_gram, conjugate, projectors, regularize
from honf_inverse_core.assembly.inventory_sampling import DRAWS, PacketSampler

from .inventory_bank import read_rows
from .inventory_encoding import (
    CAPACITY, CENTER, MAX_ROWS, RANGE, SLOTS, encode_answer, receiver_features, row_features, source_arrays,
)
from .inventory_packets import OPERATION_INDEX, check_packet
from .inventory_route_cache import InventoryRouteCache

FITTING = ("inherited", "fit_continuous", "fit_socket")
FORWARD_TRAIN = ("forward_train",)
SPLITS = ("training", "monitoring", "training_diagnostic")


def _stack(rows):
    return {name: np.stack([item[name] for item in rows]) for name in rows[0]}


def _assemble_packet(packet, source, answers, edits, *, fitting):
    rows = packet["rows"]
    check_packet(rows, fitting=fitting)
    by_class = defaultdict(list)
    for index in answers:
        edit = edits[index]
        if edit["source_id"] != source["source_id"]:
            raise ValueError("Cross-source label attached to packet")
        by_class[edit["mechanism"]].append(index)
    operators = np.zeros(MAX_ROWS, dtype=np.int64)
    features = np.zeros((MAX_ROWS, 8), dtype=np.float32)
    for i, row in enumerate(rows):
        operators[i] = OPERATION_INDEX[row["op"]]
        features[i] = row_features(row)
    array = dict(operators=operators, group_valid=np.arange(MAX_ROWS) < len(rows), features=features)
    primary = source.get("original_source", True) and not any(edits[i]["origin"] == "reverse" for i in answers)
    info = dict(family=source["family_id"],
                start=source["capture_id"] if source["power_mode"] == "socket" else "continuous",
                primary=primary, multiple=len(answers) > 1, several=len(rows) > 1,
                joint=packet["active_regions"] >= 2,
                rare=packet["stratum"] == "less_frequent" or bool(by_class.keys() & {"net_increase", "net_decrease"}),
                preservation=all(row["kind"] == "guard" for row in rows))
    if source["power_mode"] == "socket":
        info["counts"] = tuple(sorted({edits[i]["final_count"] for i in answers}))
    return array, info, list(by_class.values())


def _load_records(root, roles):
    sources, packets, edits, choices, meta = [], [], [], [], []
    identifiers = {"sources": [], "packets": [], "edits": []}
    for role in roles:
        folder = root / "bank" / role
        source_rows = read_rows(folder / "sources.jsonl")
        labels = folder if role in (*FITTING, *FORWARD_TRAIN) else folder / "private"
        edit_rows = read_rows(labels / "edits.jsonl")
        answer_offset = len(edits)
        source_offset = len(sources)
        index = {row["source_id"]: i for i, row in enumerate(source_rows)}
        sources.extend(source_rows)
        identifiers["sources"].extend(s["source_id"] for s in source_rows)
        for edit in edit_rows:
            source = source_rows[index[edit["source_id"]]]
            edits.append(encode_answer(source, edit))
            identifiers["edits"].append(edit["edit_id"])
        with np.load(labels / "answers.npz") as answers:
            offsets, indices = answers["offsets"], answers["indices"]
        with (folder / "packets.jsonl").open() as stream:
            for k, line in enumerate(stream):
                if offsets[k] == offsets[k + 1]:
                    continue
                packet = json.loads(line)
                j = index[packet["source_id"]]
                answers = indices[offsets[k]:offsets[k + 1]]
                data, info, classes = _assemble_packet(packet, source_rows[j], answers, edit_rows, fitting=True)
                choices.append([[int(i) + answer_offset for i in group] for group in classes])
                packets.append(dict(data, source=j + source_offset))
                meta.append(info)
                identifiers["packets"].append(packet["packet_id"])
    return sources, _stack(packets), _stack(edits), meta, choices, identifiers


def _route_inputs(cache, keys, treatment, path):
    features, valid, member, environment, profiles = [], [], [], [], []
    for key in keys:
        group = cache.file[f"sources/{cache.locations[key]}"]
        features.append(group["field_features"][:])
        valid.append(group["valid"][:])
        records = group[f"routes/{treatment}"]
        m = records["member"][:]
        member.append(np.pad(m, ((0, 0), (0, 0), (0, 0), (0, SLOTS - m.shape[-1]))))
        environment.append(receiver_features(records["environment_mass"][:], records["environment_features"][:]))
        if path != "Straight":
            name = "schedule_geometry" if path == "Geometry" else "schedule_member"
            values = group[name][:]
            profiles.append(np.pad(values, ((0, 0), (0, SLOTS - values.shape[1]), (0, 0))))
    return dict(groups=np.stack(features), routes=np.stack(member), environment=np.stack(environment),
                valid=np.stack(valid)), np.stack(profiles) if profiles else None


def _tensors(arrays, device):
    return {name: torch.as_tensor(value, device=device) for name, value in arrays.items()}


class TrainingPanel:
    """Immutable physical tables. The expensive observation cache is shared by all recipes."""

    def __init__(self, root, roles, configuration, device):
        self.roles = roles
        path = root / "training_tables" / ("fitting" if roles in (FITTING, FORWARD_TRAIN) else "development")
        self.path_to_tables = path
        sources = [s for role in roles for s in read_rows(root / "bank" / role / "sources.jsonl")]
        with np.load(path / "packets.npz") as archive:
            packets = dict(archive)
        with np.load(path / "edits.npz") as archive:
            edits = dict(archive)
        self.arrays = _stack([source_arrays(row) for row in sources])
        by_capture = {s["capture_id"]: s for s in sources}
        keys = list(by_capture)
        positions = {key: i for i, key in enumerate(keys)}
        self.capture = np.array([positions[s["capture_id"]] for s in sources])
        treatment, self.path = CONFIGURATIONS[configuration]
        with InventoryRouteCache(root / "capture/routes.h5") as cache:
            self.settings = cache.settings
            for key in keys:
                record = json.loads(cache.file[f"sources/{cache.locations[key]}"].attrs["record"])
                if any(record[k] != by_capture[key][k] for k in ("capture_id", "member_ids", "members", "reynolds",
                                                                "locked_survival", "locked_axes")):
                    raise ValueError("Source reference changed")
            observed, self.profiles = _route_inputs(cache, keys, treatment + "_Field_Flow", self.path)
        capture = self.capture[packets["source"]]
        valid = observed.pop("valid")[capture[:, None], packets["operators"]]
        if not (valid | ~packets["group_valid"]).all():
            bad = np.flatnonzero(~(valid | ~packets["group_valid"]).all(1))[0]
            raise ValueError(f"Invalid source support on witnessed packet {bad}")
        self.dimensions = dict(member_dim=self.arrays["members"].shape[-1],
                               global_dim=self.arrays["context"].shape[-1],
                               group_dim=observed["groups"].shape[-1] + packets["features"].shape[-1],
                               address_dim=observed["environment"].shape[-1], max_members=CAPACITY, width=96, heads=4)
        self.packets = packets
        self.edits = edits
        self.source = _tensors(self.arrays, device)
        self.observed = _tensors(observed, device)
        self.device = device
        self.rotations = None
        if self.path == "Isospectral":
            # Capture order is fixed before selecting any child. Conjugate prior to augmentation.
            self.rotations = np.random.default_rng(83041).normal(size=(len(keys), 3, SLOTS, SLOTS))

    def sampler(self, seed, split):
        return PacketSampler.load(self.path_to_tables / (split + ".npz"), seed, SPLITS.index(split))

    def schedule(self, ids, packet, q, normalization):
        valid = self.packets["group_valid"][packet]
        ops = self.packets["operators"][packet]
        profile = np.zeros((len(ids), SLOTS, self.profiles.shape[-1]))
        for j in range(MAX_ROWS):
            mask = valid[:, j]
            profile[mask] += self.profiles[ids[mask], ops[mask, j]]
        profile /= valid.sum(1)[:, None, None]
        ac = centered_gram(profile, q, normalization["m0"])
        active = np.abs(ac).max(axis=(-1, -2)) > 0
        schedule = np.zeros_like(ac)
        schedule[active] = regularize(ac[active], normalization["delta"])
        if self.rotations is not None:
            schedule[active] = conjugate(schedule[active], q[active], self.rotations[ids][active])
        return schedule

    def epoch(self, sample, normalization):
        """Apply one coherent member permutation to all member-indexed quantities."""
        answer, packet, perm = (sample[name] for name in ("answer", "packet", "permutation"))
        row = np.arange(len(answer))
        pair = row[:, None], perm
        ids = self.packets["source"][packet]
        captures = self.capture[ids]
        chosen = {name: values[answer] for name, values in self.edits.items()}
        ref, delta = chosen.pop("reference"), chosen.pop("displacement")
        scales = np.asarray(normalization["coordinate_scales"])
        survives = chosen["final"] & self.arrays["present"][ids]
        p, q = projectors(chosen["active"], survives, self.arrays["fixed"][ids], scales)

        def conjugated(blocks):
            return blocks[row[:, None, None, None], np.arange(3)[None, :, None, None],
                          perm[:, None, :, None], perm[:, None, None, :]].astype("f")

        draws = dict(projector=conjugated(p), reference=((ref[pair] - CENTER) / RANGE).astype("f"),
                     target=(delta / scales)[pair].astype("f"), noise=sample["noise"][pair], time=sample["time"])
        if self.profiles is not None:
            draws["schedule"] = conjugated(self.schedule(captures, packet, q, normalization))
        chosen["survivors"] = (perm == chosen["survivors"][:, None]).argmax(1)
        for name in ("active", "final"):
            chosen[name] = chosen[name][pair]
        chosen["power_activity"] = chosen["active"][:, :-1, 2].astype(np.int64) @ (1 << np.arange(CAPACITY))
        index = _tensors(dict(ids=ids, captures=captures, perm=perm,
                              **{k: v[packet] for k, v in self.packets.items() if k != "source"}), self.device)
        ids = index["ids"]
        slots = index["perm"]
        source = {}
        for key, array in self.source.items():
            if key in ("members", "free", "valid", "present", "power"):
                source[key] = array[ids[:, None], slots]
            elif key in ("allowed", "patterns"):
                source[key] = array[ids].gather(2, slots[:, None].expand(-1, array.shape[1], -1))
            else:
                source[key] = array[ids]
        valid = source["group_valid"] = index["group_valid"]
        for key, array in self.observed.items():
            values = array[index["captures"][:, None], index["operators"]]
            values = values * valid.reshape(*valid.shape, *([1] * (values.ndim - 2)))
            if key == "routes":
                values = values.gather(4, slots[:, None, None, None].expand_as(values))
            if key == "groups":
                values = torch.cat((values, index["features"]), -1)
            source[key] = values
        return dict(source=source, event=_tensors(chosen, self.device), **_tensors(draws, self.device))


def _slice(arrays, left, right):
    return {key: _slice(value, left, right) if isinstance(value, dict) else value[left:right]
            for key, value in arrays.items()}


class InventoryProvider:
    draws_per_family = DRAWS

    def __init__(self, root, configuration, seed, device, *, panels=None):
        self.bank = str(root)
        root = Path(root)
        if panels is None:
            summary = json.loads((root / "training_tables/fitting/summary.json").read_text())
            roles = tuple(summary["roles"])
            if roles not in (FORWARD_TRAIN, FITTING):
                raise ValueError("Unexpected training sources")
            train = TrainingPanel(root, roles, configuration, device)
            develop = train if roles == FORWARD_TRAIN else TrainingPanel(
                root, ("development_continuous",), configuration, device)
        else:
            train, develop = panels
        self.panels = train, develop
        self.dimensions = train.dimensions
        effects = train.edits["displacement"]
        active = train.edits["active"]
        scales = np.sqrt((effects ** 2).sum(0) / active.sum(0).clip(min=1))
        # The same physical normalization for every incumbent is essential to exchangeability.
        common = np.sqrt((effects[:, :-1] ** 2).sum((0, 1)) / active[:, :-1].sum((0, 1)).clip(min=1))
        scales[:-1] = common
        scales = np.maximum(scales, RANGE * .01)
        floor = json.loads((root / "capture/schedule.json").read_text())
        self.normalization = dict(train.settings["normalization"], coordinate_scales=scales.tolist(),
                                  m0=floor["m0"], delta=floor["delta"])
        self.provider = dict(families={}, source_order="bank manifest order", draws_per_family=DRAWS,
                             sampler="balanced witnessed packets, uniform mechanism then uniform distinct end",
                             routes=CONFIGURATIONS[configuration], teacher=train.settings["teacher"])
        self.splits = {}
        for split, panel in zip(SPLITS, (train, develop, train), strict=True):
            sampler, selected = panel.sampler(seed, split)
            self.provider["families"][split] = sampler.families
            self.splits[split] = (panel, sampler, selected)
        self.last_sample = None

    def state_dict(self):
        return {k: sampler.state_dict() for k, (_, sampler, _) in self.splits.items()}

    def load_state_dict(self, state):
        for key, (_, sampler, _) in self.splits.items():
            sampler.load_state_dict(state[key])

    def size(self, split):
        return len(self.provider["families"][split])

    def batches(self, split, order, batch_size, device):
        panel, sampler, selection = self.splits[split]
        sample = sampler.draw(order, SLOTS)
        sample["packet"] = selection[sample["packet"]]
        if split == "training":
            self.last_sample = sample
        tensors = panel.epoch(sample, self.normalization)
        for start in range(0, len(order), batch_size):
            yield _slice(tensors, start * DRAWS, (start + batch_size) * DRAWS)


def pack_tables(root, roles, output):
    """Compile only permitted fitting/development labels once across treatments."""
    if roles not in (FITTING, FORWARD_TRAIN, ("development_continuous",), ("inherited",)):
        raise ValueError("Assessment outcomes are excluded from the training provider")
    sources, packets, edits, metadata, choices, identifiers = _load_records(root, roles)
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "packets.npz", **packets)
    np.savez(output / "edits.npz", **edits)
    for key, values in identifiers.items():
        (output / (key + ".txt")).write_text("\n".join(values) + "\n")
    if roles == FORWARD_TRAIN:
        monitored = {s["family_id"] for s in sources if s["monitor"]}
        if not monitored or any(s["role"] != "forward_train" for s in sources):
            raise ValueError("Expected Forward TRAIN cases with a FIT diagnostic subset")
        splits = SPLITS
    else:
        selected = json.loads((root / "construction/panels.json").read_text())["panels"]
        monitored = set(selected["familiar_probe"]["selected"]) | set(selected["fit_socket_monitor"]["selected"])
        monitored |= {s["family_id"] for s in sources if s["monitor"]}
        splits = ("training", "training_diagnostic") if roles[0] == "inherited" else ("monitoring",)
    summary = dict(roles=roles, packets=len(metadata), edits=len(identifiers["edits"]), sources=len(sources))
    for split in splits:
        selection = np.array([i for i, info in enumerate(metadata)
                              if split == "training" or roles[0] == "development_continuous"
                              or info["family"] in monitored])
        sampler = PacketSampler([metadata[i] for i in selection], [choices[i] for i in selection],
                                seed=0, split=SPLITS.index(split))
        sampler.save(output / (split + ".npz"), selection)
        summary[split] = len(sampler.families)
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--forward-only", action="store_true",
                        help="Use only native Forward TRAIN layout pairs and two diagnostic draws on the same FIT subset")
    args = parser.parse_args()
    tables = ((FORWARD_TRAIN, "fitting"),) if args.forward_only else (
        (FITTING, "fitting"), (("development_continuous",), "development"))
    for roles, folder in tables:
        print(pack_tables(args.root, roles, args.root / "training_tables" / folder), flush=True)
