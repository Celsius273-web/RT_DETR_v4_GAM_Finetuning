# Run from the patched RT-DETRv4 root:
#     python bn_recalibrate.py CONFIG.yml PRETRAINED.pth OUTPUT.pth
import sys, random, numpy as np, torch
from torch.nn.modules.batchnorm import _BatchNorm
from engine.core import YAMLConfig
from engine.solver import TASKS  # registers all modules

config, source, target = sys.argv[1:]
random.seed(42); np.random.seed(42); torch.manual_seed(42)
cfg = YAMLConfig(config)
cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
state = torch.load(source, map_location="cpu", weights_only=False)
model = cfg.model
model.load_state_dict(state["ema"]["module"])
model.cuda().eval()
norms = [m for m in model.modules() if isinstance(m, _BatchNorm)]
for m in norms:
    m.train()
before = {k: v.clone() for k, v in model.named_parameters()}

loader = cfg.train_dataloader
loader.set_epoch(2)  # augmentation as in the last training epoch
with torch.no_grad():
    for step, (images, _) in enumerate(loader, 1):
        model(images.cuda())
        if step % 250 == 0:
            print(step, "batches", flush=True)

assert all(torch.equal(before[k], v) for k, v in model.named_parameters()), "weights changed"
weights = {k: v.cpu() for k, v in model.state_dict().items()}
state["model"] = weights
state["ema"]["module"] = weights
torch.save(state, target)
print("batch norm layers:", len(norms), "| batches:", step, "| batch size:", images.shape[0])
