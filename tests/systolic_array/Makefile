SIM ?= icarus
TOPLEVEL_LANG = verilog
RTL = $(PWD)/../../rtl
VERILOG_SOURCES = $(RTL)/pe.sv $(RTL)/shift_reg.sv $(RTL)/systolic_array.sv
COCOTB_TOPLEVEL = systolic_array
COCOTB_TEST_MODULES = test_systolic_array
N ?= 4
export N
COMPILE_ARGS += -g2012 -Psystolic_array.N=$(N)
include $(shell cocotb-config --makefiles)/Makefile.sim
