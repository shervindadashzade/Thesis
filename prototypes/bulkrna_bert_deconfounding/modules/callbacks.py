import lightning as L


class CNVFinetuningCallback(L.Callback):
    def __init__(
        self,
        freeze_epochs=100,
        phase1_lr=1e-4,
        phase2_lr=1e-5,
    ):
        self.freeze_epochs = freeze_epochs
        self.phase1_lr = phase1_lr
        self.phase2_lr = phase2_lr

    def freeze_all_except_cnv(self, pl_module):
        for name, param in pl_module.model.named_parameters():
            param.requires_grad = False

            if "cnv" in name:
                param.requires_grad = True

    def unfreeze_all(self, pl_module):
        for param in pl_module.model.parameters():
            param.requires_grad = True

    def set_lr(self, trainer, lr):
        for optimizer in trainer.optimizers:
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

    def on_train_start(self, trainer, pl_module):
        print("Phase 1: Training CNV layers only")

        self.freeze_all_except_cnv(pl_module)
        self.set_lr(trainer, self.phase1_lr)

    def on_train_epoch_start(self, trainer, pl_module):
        if trainer.current_epoch == self.freeze_epochs:
            print("Phase 2: Unfreezing full model")

            self.unfreeze_all(pl_module)
            self.set_lr(trainer, self.phase2_lr)


class GRLLambdaScheduler(L.Callback):
    def __init__(self, schedule_fn):
        super().__init__()
        self.schedule_fn = schedule_fn

    def on_train_batch_start(self, trainer: L.Trainer, module, batch, batch_idx):
        step = trainer.global_step
        max_steps = trainer.estimated_stepping_batches

        new_lambda = float(self.schedule_fn(step, max_steps))
        module.model.grl.lambda_ = new_lambda

        if hasattr(trainer.logger, "log_metrics"):
            trainer.logger.log_metrics({"grl_lambda": new_lambda}, step=step)
