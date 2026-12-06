# train.py with batch normalization frozen. Copy to the RT-DETRv4 root and use in place of train.py.
import runpy
from torch.nn.modules.batchnorm import _BatchNorm

_train = _BatchNorm.train
def _frozen(self, mode=True):
    _train(self, False)          # keep running statistics fixed
    self.requires_grad_(False)   # keep scale and shift fixed
    return self
_BatchNorm.train = _frozen
runpy.run_path("train.py", run_name="__main__")
