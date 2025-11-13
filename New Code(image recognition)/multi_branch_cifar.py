import torch
import torch.nn as nn

class BlueprintModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.module_0 = nn.Sequential(nn.Conv2d(3, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)), nn.ReLU(), nn.MaxPool2d(kernel_size=2, stride=2), nn.Conv2d(32, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)), nn.ReLU(), nn.MaxPool2d(kernel_size=2, stride=2))
        self.module_1 = nn.Sequential(nn.Conv2d(3, 16, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)), nn.ReLU(), nn.Conv2d(16, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)), nn.ReLU(), nn.AdaptiveAvgPool2d(output_size=(8, 8)))
        self.module_2 = nn.Sequential(nn.Flatten(), nn.Linear(4096, 256, bias=True), nn.ReLU(), nn.Linear(256, 10, bias=True))

        # Input adapter layers
        self.input_adapter_0 = nn.Identity()
        self.input_adapter_1 = nn.Identity()

        # Internal adapter layers (multiple inputs)
        # Adapter for module 2
        self.adapter_2_0 = nn.Sequential(nn.Flatten(), nn.Linear(4096, 2048, bias=True))
        self.adapter_2_1 = nn.Flatten()

        # Single connection adapter layers
        self.single_0_to_2 = nn.Flatten()
        self.single_1_to_2 = nn.Flatten()

    def forward(self, x):
        outputs = {}

        # Module 0 - Input from network input (with input adapter)
        adapted_input_0 = self.input_adapter_0(x)
        outputs[0] = self.module_0(adapted_input_0)

        # Module 1 - Input from network input (with input adapter)
        adapted_input_1 = self.input_adapter_1(x)
        outputs[1] = self.module_1(adapted_input_1)

        # Module 2 - Multiple inputs with adapter
        branch_2_0 = self.adapter_2_0(outputs[0])
        branch_2_1 = self.adapter_2_1(outputs[1])
        merged = torch.cat([branch_2_0, branch_2_1], dim=1)
        outputs[2] = self.module_2(merged)

        return outputs[2]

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