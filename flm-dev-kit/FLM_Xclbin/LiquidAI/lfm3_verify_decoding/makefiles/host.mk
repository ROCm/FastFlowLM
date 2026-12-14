# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

.PHONY: host
host:
	$(MAKE) -C $(HOME_DIR)/../../../FLM_DLL/detail/lfm3_npu harness
