from torchic.nn.module import ModuleList

# si puo' creare una classe Module nel momento in cui vedi che ci sono delle
# cose che sono uguali per ogni classe. Ad esempio, Linear e Sequential hanno
# entrambi bisogno di un metodo che cambi device e che permetta di salvare su
# file. Quando ne avrai bisongo, implementalo.
# Esempio:

# PyTorch compliant
class Sequential(ModuleList):

    def __init__(self, *args):
        super().__init__(args)

    def __getitem__(self, index):
        return self.modules[index]