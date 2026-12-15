# Runtime-configured training segments

`tools/launch_training_segment.py` launches an existing public training CLI in tmux. The scientific recipe remains unchanged. Runtime JSON supplies `recipe_path`, `run_output`, `device`, `stop_after_epoch`, `resume`, `segment_root` and `tmux_session`; optional settings are `python`, `trainer`, `working_directory`, `pythonpath`, `threads`, `open_file_limit` and `review_epochs`. The default trainer is `tools/relation_anchored_train.py` and uses its ordinary `fit`, recipe, output, stop, device and latest-resume arguments. No case or round is selected by the launcher.

```bash
python tools/launch_training_segment.py --runtime RUNTIME.json --device "$DEVICE" --stop-after 100 --print-command
```

Remove `--print-command` only for an authorized fit. `resume: true` always requests the latest checkpoint; `resume: "auto"` starts fresh when no latest checkpoint exists and resumes once it does. The public trainer validates the recipe, checkpoint, requested stop, lock and saved recording definitions. Changing a segment stop does not reset its scientific horizon or optimizer schedule. Device choice belongs to runtime configuration or the CLI override.

Every launch creates a separate timestamped directory below `segment_root`. It retains `launch.sh`, the runtime values actually used, `launch_receipt.json` with source revision and command, the available tracked-source diff and trainer entry-point copy, `process.log`, GNU `process_time.txt` and `exit.json` containing the training exit code. Later launches do not replace earlier logs, costs or receipts. Each tmux name includes its segment timestamp, and the shell survives client disconnection. Missing exit/time completion remains visible as an unfinished process record.

For fresh fits, keep `segment_root` outside `run_output`: the public trainer requires an empty fresh output and owns its artifact creation. Use the run's own storage accounting root for per-run budgets, or a genuine aggregate root with the declared aggregate cap. Keep model-specific milestones, validation law, curve cadence and retention in the existing recipe and checkpoint. The launcher records the runtime review ages without adding a monitor, resource lock or new scientific gate.
