"""W&B metric names and axes shared by the speaker inversion experiments."""

VALIDATION_GROUPS = (
    "initial_validation",
    "final_validation",
    "initial_validation_macro",
    "best_validation_macro",
)


def configure_wandb_metrics(run):
    # W&B's internal _step counts log calls. Training may resume from an older
    # checkpoint or append an initial evaluation, so keep its axis separate.
    run.define_metric("step")
    run.define_metric("*", step_metric="step", step_sync=False)


def validation_metrics(group, metrics):
    return {f"{group}/{key.removeprefix('validation/')}": value for key, value in metrics.items()}


def wandb_summary(summary):
    """Use the same flat names in summary and history; retain local JSON schemas."""
    result = {}
    for key, value in summary.items():
        if key in VALIDATION_GROUPS:
            result.update(validation_metrics(key, value))
        else:
            result[key] = value
    return result
