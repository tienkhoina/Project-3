import torch
import torch.nn as nn

class BlueprintModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.module_0 = nn.Sequential(nn.Conv2d(3, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)), nn.ReLU())
        self.module_1 = nn.Sequential(nn.Conv2d(32, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)), nn.ReLU(), nn.MaxPool2d(kernel_size=2, stride=2))
        self.module_2 = nn.Sequential(nn.Flatten(), nn.Linear(12288, 512, bias=True), nn.ReLU())
        self.module_3 = nn.Sequential(nn.Flatten(), nn.Linear(4096, 256, bias=True), nn.ReLU(), nn.Linear(256, 10, bias=True))

        # Input adapter layers
        self.input_adapter_0 = nn.Identity()
        self.input_adapter_1 = nn.Conv2d(3, 32, kernel_size=(1, 1))

        # Internal adapter layers (multiple inputs)
        # Adapter for module 2
        self.adapter_2_0 = nn.Sequential(nn.Flatten(), nn.Linear(32768, 6144, bias=True))
        self.adapter_2_1 = nn.Sequential(nn.Flatten(), nn.Linear(16384, 6144, bias=True))

        # Single connection adapter layers
        self.single_0_to_2 = nn.Sequential(nn.Flatten(), nn.Linear(32768, 12288, bias=True))
        self.single_1_to_2 = nn.Sequential(nn.Flatten(), nn.Linear(16384, 12288, bias=True))
        self.single_2_to_3 = nn.Linear(512, 4096, bias=True)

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

        # Module 3 - Single input from module 2
        adapted_input_3 = self.single_2_to_3(outputs[2])
        outputs[3] = self.module_3(adapted_input_3)

        return outputs[3]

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