import torch
import torch.nn as nn

class BlueprintModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.module_0 = nn.Sequential(nn.Conv2d(3, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)), nn.ReLU(), nn.MaxPool2d(kernel_size=2, stride=2), nn.Conv2d(32, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)), nn.ReLU(), nn.MaxPool2d(kernel_size=2, stride=2))
        self.module_1 = nn.Sequential(nn.Flatten(), nn.Linear(4096, 256, bias=True), nn.ReLU(), nn.Linear(256, 10, bias=True))

        # Input adapter layers
        self.input_adapter_0 = nn.Identity()

        # Single connection adapter layers
        self.single_0_to_1 = nn.Flatten()

    def forward(self, x):
        outputs = {}

        # Module 0 - Input from network input (with input adapter)
        adapted_input_0 = self.input_adapter_0(x)
        outputs[0] = self.module_0(adapted_input_0)

        # Module 1 - Single input from module 0
        adapted_input_1 = self.single_0_to_1(outputs[0])
        outputs[1] = self.module_1(adapted_input_1)

        return outputs[1]

    def validate_shapes(self, batch_size=2):
        """Validate shape compatibility"""
        x = torch.randn(batch_size, 3, 32, 32)
        print(f"Input shape: {x.shape}")
        try:
            output = self.forward(x)
            print(f"Output shape: {output.shape}")
            print("✅ Shape validation passed!")
            return True
        except Exception as e:
            print(f"❌ Shape validation failed: {e}")
            return False