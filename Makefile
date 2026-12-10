# # this makefile was adapated from vortex/build/tests/regression/vecadd
# # normally this variable points to ../../.., but now, vortex lives
# # in ../vortex, so this gets the ahbsolute path to that forlder
# VORTEX_HOME := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../vortex)

# # ROOT_DIR is overwritten in common.mk, so this forces this definition to take precendence
# override ROOT_DIR := $(VORTEX_HOME)/build

# # config.mk has the env vars for simx and verilator and stuff i think
# include $(ROOT_DIR)/config.mk

# PROJECT := nerf
# SRC_DIR := $(CURDIR)
# SRCS    := $(SRC_DIR)/main.cpp $(SW_COMMON_DIR)/rvfloats.cpp $(SW_COMMON_DIR)/softfloat_ext.cpp
# VX_SRCS := $(SRC_DIR)/kernel.cpp

# CXXFLAGS += -I$(THIRD_PARTY_DIR)/softfloat/source/include
# CXXFLAGS   += -Wno-error
# VX_CFLAGS  += -Wno-error

# LDFLAGS  += $(THIRD_PARTY_DIR)/softfloat/build/Linux-x86_64-GCC/softfloat.a

# OPTS ?= -n64
# KERNEL_LIB := vortex2

# THREADS ?= 8
# override CONFIGS += -DVX_CFG_NUM_THREADS=$(THREADS) -DVX_CFG_ISSUE_WIDTH=2 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_ZFHMIN_ENABLE -DVX_CFG_EXT_A_ENABLE
# CONFIGS := $(if $(findstring -DVX_CFG_EXT_TCU_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_TCU_ENABLE)

# # this file has all the definitions needed to build the project
# # ig uess its abstracted out of all the test make files into one shared file
# # anyways, all the make targets live in this file, including run-simx
# include $(ROOT_DIR)/tests/regression/common.mk
# CXXFLAGS += -I$(VORTEX_HOME)/sw/common \
#             -I$(VORTEX_HOME)/third_party/softfloat/source/include \
#             -Wno-error



# this makefile was adapated from vortex/build/tests/regression/vecadd
# normally this variable points to ../../.., but now, vortex lives
# in ../vortex, so this gets the ahbsolute path to that forlder

VORTEX_HOME := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../vortex)

#ROOT_DIR is overwritten in common.mk, so this forces this definition to take precendence
override ROOT_DIR := $(VORTEX_HOME)/build

# config.mk has the env vars for simx and verilator and stuff i think
include $(ROOT_DIR)/config.mk

PROJECT := nerf
SRC_DIR := $(CURDIR)
SRCS    := $(SRC_DIR)/mainneurex.cpp $(SW_COMMON_DIR)/rvfloats.cpp $(SW_COMMON_DIR)/softfloat_ext.cpp
VX_SRCS := $(SRC_DIR)/kernelneurex.cpp

CXXFLAGS += -I$(THIRD_PARTY_DIR)/softfloat/source/include
LDFLAGS  += $(THIRD_PARTY_DIR)/softfloat/build/Linux-x86_64-GCC/softfloat.a

OPTS ?= -n64
KERNEL_LIB := vortex2

THREADS ?= 8
override CONFIGS += -DVX_CFG_NUM_THREADS=$(THREADS) -DVX_CFG_ISSUE_WIDTH=2 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_ZFHMIN_ENABLE -DVX_CFG_EXT_A_ENABLE
CONFIGS := $(if $(findstring -DVX_CFG_EXT_TCU_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_TCU_ENABLE)

# this file has all the definitions needed to build the project
# ig uess its abstracted out of all the test make files into one shared file
# anyways, all the make targets live in this file, including run-simx
include $(ROOT_DIR)/tests/regression/common.mk
CXXFLAGS += -I$(VORTEX_HOME)/sw/common \
            -I$(VORTEX_HOME)/third_party/softfloat/source/include \
            -Wno-error