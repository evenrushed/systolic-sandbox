SIM ?= icarus
TOPLEVEL_LANG = verilog
VERILOG_SOURCES = $(PWD)/../../rtl/pe.sv
COCOTB_TOPLEVEL = pe
COCOTB_TEST_MODULES = test_pe
COMPILE_ARGS += -g2012
include $(shell cocotb-config --makefiles)/Makefile.sim
