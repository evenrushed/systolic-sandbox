SIM ?= icarus
TOPLEVEL_LANG = verilog
RTL = $(PWD)/../../rtl
VERILOG_SOURCES = $(RTL)/pe.sv $(RTL)/shift_reg.sv $(RTL)/systolic_array.sv $(RTL)/matmul_engine.sv
COCOTB_TOPLEVEL = matmul_engine
COCOTB_TEST_MODULES = test_mnist
N ?= 8
MAX_DIM ?= 1024
IMAGES ?= 256
export N MAX_DIM IMAGES
COMPILE_ARGS += -g2012 -Pmatmul_engine.N=$(N) -Pmatmul_engine.MAX_DIM=$(MAX_DIM)
include $(shell cocotb-config --makefiles)/Makefile.sim
