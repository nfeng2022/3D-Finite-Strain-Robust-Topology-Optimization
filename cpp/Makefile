CXX      ?= clang++
UNAME_S  := $(shell uname -s)

CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Iinclude

ifeq ($(UNAME_S),Darwin)
    SDK_PATH := $(shell xcrun --show-sdk-path 2>/dev/null)
    ifneq ($(SDK_PATH),)
        CXXFLAGS += -isystem $(SDK_PATH)/usr/include/c++/v1
    endif
    CXXFLAGS += -mcpu=native
    LDFLAGS  := -framework Accelerate -lpthread
else
    CXXFLAGS += -march=native -DRTO3D_USE_EIGEN
    LDFLAGS  := -lpthread
endif

BUILD_DIR := build

.PHONY: all clean test

all: $(BUILD_DIR)/rto3d_cli $(BUILD_DIR)/test_cpp_3d

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/rto3d_cli: src/main.cpp include/rto3d/*.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/main.cpp -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_cpp_3d: tests/test_cpp_3d.cpp include/rto3d/*.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_cpp_3d.cpp -o $@ $(LDFLAGS)

test: $(BUILD_DIR)/test_cpp_3d
	./$(BUILD_DIR)/test_cpp_3d

clean:
	rm -rf $(BUILD_DIR)
