from torchic.nn.module import ModuleList



# PyTorch compliant
class Sequential(ModuleList):

    def __init__(self, *args):
        super().__init__(args)

    def __getitem__(self, index):
        return self.modules[index]