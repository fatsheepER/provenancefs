ifeq ($(origin CC), default)
CC := gcc
endif
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror -D_GNU_SOURCE
LDFLAGS ?= -static
BUILD_DIR := build
OBJ_DIR := $(BUILD_DIR)/obj

COMMON_SRCS := \
	common/pf_buf.c \
	common/pf_b64.c \
	common/pf_json.c \
	common/pf_rpc.c

COMMON_HDRS := \
	common/pf_buf.h \
	common/pf_b64.h \
	common/pf_json.h \
	common/pf_rpc.h

COMMON_OBJS := $(patsubst %.c,$(OBJ_DIR)/%.o,$(COMMON_SRCS))

FSOP_SRCS := \
	pf-fsop/main.c \
	pf-fsop/fsop_util.c \
	pf-fsop/fsop_rw.c \
	pf-fsop/fsop_find.c \
	pf-fsop/fsop_reap.c

FSOP_HDRS := pf-fsop/fsop.h
FSOP_OBJS := $(patsubst %.c,$(OBJ_DIR)/%.o,$(FSOP_SRCS))

PF_TRACE_SRCS := \
	pf-trace/main.c \
	pf-trace/json_out.c \
	pf-trace/path_resolve.c \
	pf-trace/syscall_decode.c \
	pf-trace/fd_table.c

PF_TRACE_HDRS := pf-trace/pf_trace.h
PF_TRACE_OBJS := $(patsubst %.c,$(OBJ_DIR)/%.o,$(PF_TRACE_SRCS))

# Populated by TB4-R1-1.2 (pf, board, pf-fsop) and TB4-R1-1.3 (pf-trace).
TARGETS := \
	$(BUILD_DIR)/pf \
	$(BUILD_DIR)/board \
	$(BUILD_DIR)/pf-fsop \
	$(BUILD_DIR)/pf-trace

.PHONY: all clean check-compiler verify-static

all: $(TARGETS)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(OBJ_DIR)/common/%.o: common/%.c $(COMMON_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ_DIR)/pf/%.o: pf/%.c $(COMMON_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ_DIR)/board/%.o: board/%.c $(COMMON_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ_DIR)/pf-fsop/%.o: pf-fsop/%.c $(COMMON_HDRS) $(FSOP_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ_DIR)/pf-trace/%.o: pf-trace/%.c $(PF_TRACE_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(BUILD_DIR)/pf: $(OBJ_DIR)/pf/main.o $(COMMON_OBJS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^

$(BUILD_DIR)/board: $(OBJ_DIR)/board/main.o $(COMMON_OBJS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^

$(BUILD_DIR)/pf-fsop: $(FSOP_OBJS) $(COMMON_OBJS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^

$(BUILD_DIR)/pf-trace: $(PF_TRACE_OBJS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^

check-compiler:
	@$(CC) --version | head -n 1

verify-static: all
	@file $(TARGETS)
	@for bin in $(TARGETS); do \
		if ldd "$$bin" >/dev/null 2>&1; then \
			echo "ERROR: $$bin has dynamic library dependencies"; \
			ldd "$$bin"; \
			exit 1; \
		fi; \
	done
	@echo "OK: all targets are statically linked ELF binaries with zero dynamic dependencies"

clean:
	@rm -rf $(BUILD_DIR)
