import torch
import torch.nn as nn

class BlueprintModel(nn.Module):
    def __init__(self):
        super().__init__()

        # Module 0 (ID=feature_extractor, type=feature_extractor)
        self.module_0 = nn.Sequential(nn.Conv2d(3, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=True), nn.ReLU(inplace=False), nn.Conv2d(32, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=True), nn.ReLU(inplace=False), nn.MaxPool2d(kernel_size=2, stride=2, padding=0), nn.Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=True), nn.BatchNorm2d(128), nn.ReLU(inplace=False))
        # Module 1 (ID=parallel_conv1, type=parallel_conv)
        self.module_1 = nn.Sequential(nn.Conv2d(32, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=True), nn.ReLU(inplace=False), nn.Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=True), nn.ReLU(inplace=False))
        # Module 2 (ID=parallel_conv2, type=parallel_conv)
        self.module_2 = nn.Sequential(nn.Conv2d(32, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=True), nn.ReLU(inplace=False), nn.Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=True), nn.ReLU(inplace=False))
        # Module 3 (ID=residual_block1, type=residual)
        self.module_3 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=True), nn.BatchNorm2d(64), nn.ReLU(inplace=False), nn.Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=True), nn.BatchNorm2d(64))
        # Module 4 (ID=residual_block2, type=residual)
        self.module_4 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=True), nn.BatchNorm2d(64), nn.ReLU(inplace=False), nn.Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=True), nn.BatchNorm2d(64))
        # Module 5 (ID=attention_module, type=attention)
        self.module_5 = nn.Sequential(nn.AdaptiveAvgPool2d(output_size=(1, 1)), nn.Flatten(start_dim=1, end_dim=-1), nn.Linear(128, 64, bias=True), nn.ReLU(inplace=False), nn.Linear(64, 128, bias=True), nn.Sigmoid())
        # Module 6 (ID=spatial_reducer, type=spatial_reducer)
        self.module_6 = nn.Sequential(nn.AdaptiveAvgPool2d(output_size=(8, 8)), nn.Conv2d(128, 64, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True), nn.ReLU(inplace=False))
        # Module 7 (ID=skip_adapter1, type=skip_adapter)
        self.module_7 = nn.Sequential(nn.Conv2d(32, 64, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True), nn.BatchNorm2d(64))
        # Module 8 (ID=feature_merger, type=merger)
        self.module_8 = nn.Sequential(nn.Conv2d(256, 128, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True), nn.BatchNorm2d(128), nn.ReLU(inplace=False))
        # Module 9 (ID=multi_input_module, type=multi_input)
        self.module_9 = nn.Sequential(nn.Identity())
        # Module 10 (ID=complex_classifier, type=classifier)
        self.module_10 = nn.Sequential(nn.AdaptiveAvgPool2d(output_size=(4, 4)), nn.Flatten(start_dim=1, end_dim=-1), nn.Linear(2048, 512, bias=True), nn.ReLU(inplace=False), nn.Dropout(p=0.5), nn.Linear(512, 256, bias=True), nn.ReLU(inplace=False), nn.Linear(256, 10, bias=True))
        # Module 11 (ID=final_merger, type=final_merger)
        self.module_11 = nn.Sequential(nn.Conv2d(256, 128, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True), nn.BatchNorm2d(128), nn.ReLU(inplace=False))

        # Multi-input adapters
        # multi adapter for module 3
        self.adapter_multi_3_0 = nn.Conv2d(128, 64, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True)
        self.adapter_multi_3_1 = nn.Conv2d(128, 64, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True)
        self.merge_adapter_multi_3 = nn.Conv2d(128, 64, kernel_size=(1, 1))
        # multi adapter for module 8
        self.adapter_multi_8_0 = nn.Sequential(nn.AdaptiveAvgPool2d(output_size=(8, 8)), nn.Conv2d(128, 256, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True))
        self.adapter_multi_8_1 = nn.Sequential(nn.AdaptiveAvgPool2d(output_size=(8, 8)), nn.Conv2d(128, 256, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True))
        self.adapter_multi_8_2 = nn.Sequential(nn.AdaptiveAvgPool2d(output_size=(8, 8)), nn.Conv2d(64, 256, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True))
        self.adapter_multi_8_3 = nn.Conv2d(64, 256, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True)
        self.adapter_multi_8_4 = nn.Sequential(nn.Linear(128, 256, bias=True), nn.Unflatten(1, (256, 1, 1)), nn.AdaptiveAvgPool2d(output_size=(8, 8)))
        self.merge_adapter_multi_8 = nn.Conv2d(1280, 256, kernel_size=(1, 1))
        # multi adapter for module 4
        self.adapter_multi_4_0 = nn.Identity()
        self.adapter_multi_4_1 = nn.Identity()
        self.adapter_multi_4_2 = nn.Conv2d(128, 64, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True)
        self.merge_adapter_multi_4 = nn.Conv2d(192, 64, kernel_size=(1, 1))
        # multi adapter for module 9
        self.adapter_multi_9_0 = nn.Sequential(nn.Unflatten(1, (128, 1, 1)), nn.AdaptiveAvgPool2d(output_size=(16, 16)))
        self.adapter_multi_9_1 = nn.Upsample(size=(16, 16), mode='bilinear', align_corners=False)
        self.adapter_multi_9_2 = nn.Conv2d(64, 128, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True)
        self.merge_adapter_multi_9 = nn.Conv2d(384, 128, kernel_size=(1, 1))
        # multi adapter for module 11
        self.adapter_multi_11_0 = nn.Sequential(nn.Upsample(size=(16, 16), mode='bilinear', align_corners=False), nn.Conv2d(128, 256, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True))
        self.adapter_multi_11_1 = nn.Conv2d(64, 256, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True)
        self.merge_adapter_multi_11 = nn.Conv2d(512, 256, kernel_size=(1, 1))
        # multi adapter for module 10
        self.adapter_multi_10_0 = nn.Identity()
        self.adapter_multi_10_1 = nn.Identity()
        self.merge_adapter_multi_10 = nn.Conv2d(256, 128, kernel_size=(1, 1))

        # Single-edge adapters
        # adapter for edge 0->1
        self.adapter_single_0_1_0 = nn.Conv2d(128, 32, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True)
        # adapter for edge 0->2
        self.adapter_single_0_2_0 = nn.Conv2d(128, 32, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True)
        # adapter for edge 0->7
        self.adapter_single_0_7_0 = nn.Conv2d(128, 32, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True)

    def forward(self, x):
        outputs = {}

        # Module 0 (root)
        outputs[0] = self.module_0(x)

        # Module 1 - single from 0
        a_0_1 = self.adapter_single_0_1_0(outputs[0])
        outputs[1] = self.module_1(a_0_1)

        # Module 2 - single from 0
        a_0_2 = self.adapter_single_0_2_0(outputs[0])
        outputs[2] = self.module_2(a_0_2)

        # Module 5 - single from 0
        outputs[5] = self.module_5(outputs[0])

        # Module 6 - single from 0
        outputs[6] = self.module_6(outputs[0])

        # Module 7 - single from 0
        a_0_7 = self.adapter_single_0_7_0(outputs[0])
        outputs[7] = self.module_7(a_0_7)

        # Module 3 - multi-input from [0, 1]
        a_3_0 = self.adapter_multi_3_0(outputs[0])
        a_3_1 = self.adapter_multi_3_1(outputs[1])
        merged_3 = torch.cat([a_3_0, a_3_1], dim=1)
        adapted_3 = self.merge_adapter_multi_3(merged_3)
        outputs[3] = self.module_3(adapted_3)

        # Module 8 - multi-input from [1, 2, 3, 6, 5]
        a_8_0 = self.adapter_multi_8_0(outputs[1])
        a_8_1 = self.adapter_multi_8_1(outputs[2])
        a_8_2 = self.adapter_multi_8_2(outputs[3])
        a_8_3 = self.adapter_multi_8_3(outputs[6])
        a_8_4 = self.adapter_multi_8_4(outputs[5])
        merged_8 = torch.cat([a_8_0, a_8_1, a_8_2, a_8_3, a_8_4], dim=1)
        adapted_8 = self.merge_adapter_multi_8(merged_8)
        outputs[8] = self.module_8(adapted_8)

        # Module 4 - multi-input from [7, 3, 2]
        a_4_0 = self.adapter_multi_4_0(outputs[7])
        a_4_1 = self.adapter_multi_4_1(outputs[3])
        a_4_2 = self.adapter_multi_4_2(outputs[2])
        merged_4 = torch.cat([a_4_0, a_4_1, a_4_2], dim=1)
        adapted_4 = self.merge_adapter_multi_4(merged_4)
        outputs[4] = self.module_4(adapted_4)

        # Module 9 - multi-input from [5, 8, 4]
        a_9_0 = self.adapter_multi_9_0(outputs[5])
        a_9_1 = self.adapter_multi_9_1(outputs[8])
        a_9_2 = self.adapter_multi_9_2(outputs[4])
        merged_9 = torch.cat([a_9_0, a_9_1, a_9_2], dim=1)
        adapted_9 = self.merge_adapter_multi_9(merged_9)
        outputs[9] = self.module_9(adapted_9)

        # Module 11 - multi-input from [8, 4]
        a_11_0 = self.adapter_multi_11_0(outputs[8])
        a_11_1 = self.adapter_multi_11_1(outputs[4])
        merged_11 = torch.cat([a_11_0, a_11_1], dim=1)
        adapted_11 = self.merge_adapter_multi_11(merged_11)
        outputs[11] = self.module_11(adapted_11)

        # Module 10 - multi-input from [9, 11]
        a_10_0 = self.adapter_multi_10_0(outputs[9])
        a_10_1 = self.adapter_multi_10_1(outputs[11])
        merged_10 = torch.cat([a_10_0, a_10_1], dim=1)
        adapted_10 = self.merge_adapter_multi_10(merged_10)
        outputs[10] = self.module_10(adapted_10)

        return outputs[10]

    def validate_shapes(self, batch_size=2):
        """Quick forward signal to validate generated model shapes."""
        x = torch.randn(batch_size, 3, 32, 32)
        try:
            out = self.forward(x)
            print('✅ validate_shapes OK, output:', out.shape)
            return True
        except Exception as e:
            import traceback
            print('❌ validate_shapes failed:', e)
            traceback.print_exc()
            return False