#!/usr/bin/env python3
"""Train or resume a stand-alone Thermal finite-response study arm."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from channelthermal.inverse.field_response_data import MIXED, RESPONSE_BUDGETS, ResponseRunRecipe, ThermalResponseData
from channelthermal.inverse.field_response_fit import fit_thermal_response
from honf_inverse_core.assembly.field_encoding import ALIGNED_RESPONSE, RESPONSE_TREATMENTS, SAME_SUPPORT_GEOMETRIC_RESPONSE


PREDECESSORS = {
    "Permission_Conditioned_Cyclic_Uniform_Response": (False, False, False),
    "Physical_Cyclic_Uniform_Response": (True, False, False),
    "Physical_Rotating_Uniform_Response": (True, True, False),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--r9", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--projected-values", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--relation", choices=RESPONSE_TREATMENTS, default=ALIGNED_RESPONSE)
    parser.add_argument("--budget", choices=RESPONSE_BUDGETS, default=MIXED)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--predecessor", choices=PREDECESSORS)
    parser.add_argument("--decision-contrast", action="store_true")
    parser.add_argument("--fitted-labels", type=Path)
    parser.add_argument("--monitor-labels", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--technical", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if args.decision_contrast and (args.predecessor or args.budget != MIXED
                                   or args.relation not in (ALIGNED_RESPONSE, SAME_SUPPORT_GEOMETRIC_RESPONSE)):
        parser.error("Decision contrast requires measured and eligible weak labels and a native-support relation treatment")
    if not args.decision_contrast and (args.fitted_labels or args.monitor_labels
                                      or args.relation == SAME_SUPPORT_GEOMETRIC_RESPONSE):
        parser.error("The native-support control and FIT addenda require --decision-contrast")
    if args.predecessor and (args.relation, args.budget, args.seed) != (ALIGNED_RESPONSE, MIXED, 0):
        parser.error("The three prescribed predecessors use mixed labels, aligned relations and seed zero")
    if args.seed == 2 and args.budget != MIXED:
        parser.error("Seed two expansion applies only to mixed-fidelity models")
    if args.technical and args.stop not in (1, 2):
        parser.error("Technical recovery requires a one- or two-epoch stop")
    started = perf_counter()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    physical, rotate, functional = PREDECESSORS.get(args.predecessor, (True, True, True))
    recipe = ResponseRunRecipe(args.relation, args.budget, args.seed, physical, rotate, functional,
                               decision_contrast=args.decision_contrast)
    name = args.predecessor or f"{args.relation}__{args.budget}"
    if args.decision_contrast:
        name = "Decision_Contrast_Response" if args.relation == ALIGNED_RESPONSE else "Geometry_Decision_Contrast_Response"
    normalization = json.loads(args.normalization.read_text())["normalization"]
    data = ThermalResponseData(bank=args.bank, r9=args.r9, normalization=normalization, response_values=args.projected_values,
                               recipe=recipe, run=args.run, technical=args.technical, fitted_labels=args.fitted_labels,
                               monitor_labels=args.monitor_labels)

    result = fit_thermal_response(data, name=name, device=device, stop=args.stop, resume=args.resume,
                                  quiet=args.quiet, technical=args.technical, process_started=started,
                                  runtime_receipt={"fidelity_budget": args.budget})
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
