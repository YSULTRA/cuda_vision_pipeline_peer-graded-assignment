# Makefile — CUDA Vision Pipeline
# Usage: make all | make clean
NVCC      := nvcc
NVCCFLAGS := -O3 -std=c++17 -arch=sm_75 \
             -Xcompiler -Wall,-Wno-unused-variable
INCLUDES  := -I src -I src/core -I src/kernels \
             -I /usr/include/opencv4
LIBS      := -lopencv_core -lopencv_imgcodecs \
             -lopencv_imgproc -lstdc++fs
TARGET    := bin/vision_pipeline
SRCS := src/app/main.cu \
        src/app/image_io.cpp \
        src/app/pipeline_config.cpp \
        src/kernels/normalize.cu \
        src/kernels/denoise.cu \
        src/kernels/resize.cu \
        src/kernels/superres.cu \
        src/kernels/edge_sharpen.cu \
        src/kernels/histogram.cu \
        src/kernels/metrics.cu
all: $(TARGET)
$(TARGET): $(SRCS)
	@mkdir -p bin
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) $(SRCS) -o $(TARGET) $(LIBS)
	@echo BUILD_OK
clean:
	rm -f $(TARGET) data/output/*.png data/logs/*.csv data/logs/*.log
