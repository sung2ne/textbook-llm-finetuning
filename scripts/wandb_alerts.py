"""W&B 알림 설정."""
import wandb


class WandBAlertCallback:
    """W&B Slack/이메일 알림을 위한 커스텀 콜백."""

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None:
            return

        eval_loss = metrics.get("eval_loss", float("inf"))

        # eval_loss가 이전 최솟값 대비 10% 이상 증가하면 알림
        if hasattr(self, "_best_loss") and eval_loss > self._best_loss * 1.1:
            wandb.alert(
                title="오버피팅 의심",
                text=f"eval_loss: {eval_loss:.4f} (최솟값: {self._best_loss:.4f})",
                level=wandb.AlertLevel.WARN,
            )

        if not hasattr(self, "_best_loss") or eval_loss < self._best_loss:
            self._best_loss = eval_loss
