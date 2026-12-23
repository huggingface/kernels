#include <torch/torch.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <string>

// Include the auto-generated header with the embedded metallib.
#ifdef EMBEDDED_METALLIB_HEADER
#include EMBEDDED_METALLIB_HEADER
#else
#error "EMBEDDED_METALLIB_HEADER not defined"
#endif

namespace {

id<MTLBuffer> getMTLBufferStorage(const torch::Tensor &tensor) {
  return __builtin_bit_cast(id<MTLBuffer>, tensor.storage().data());
}

void check_tensors(torch::Tensor const &out, torch::Tensor const &input) {
  TORCH_CHECK(input.device().is_mps(), "input must be an MPS tensor");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  TORCH_CHECK(input.scalar_type() == torch::kFloat,
              "only float32 is supported");
  TORCH_CHECK(input.sizes() == out.sizes(),
              "Tensors must have the same shape. Got input shape: ",
              input.sizes(), " and output shape: ", out.sizes());
  TORCH_CHECK(input.scalar_type() == out.scalar_type(),
              "Tensors must have the same data type");
  TORCH_CHECK(input.device() == out.device(),
              "Tensors must be on the same device");
}

void dispatch_elementwise(std::string const &kernel_name, torch::Tensor &out,
                          torch::Tensor const &input) {
  check_tensors(out, input);
  if (input.numel() == 0) {
    return;
  }

  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();

    NSError *error = nil;
    id<MTLLibrary> library =
        EMBEDDED_METALLIB_NAMESPACE::createLibrary(device, &error);
    TORCH_CHECK(library, "Failed to create Metal library from embedded data: ",
                error.localizedDescription.UTF8String);

    id<MTLFunction> function = [library
        newFunctionWithName:[NSString
                                stringWithUTF8String:kernel_name.c_str()]];
    TORCH_CHECK(function, "Failed to find Metal function ", kernel_name);

    id<MTLComputePipelineState> pso =
        [device newComputePipelineStateWithFunction:function error:&error];
    TORCH_CHECK(pso, error.localizedDescription.UTF8String);

    id<MTLCommandBuffer> commandBuffer = torch::mps::get_command_buffer();
    TORCH_CHECK(commandBuffer, "Failed to retrieve command buffer reference");

    dispatch_queue_t serialQueue = torch::mps::get_dispatch_queue();

    dispatch_sync(serialQueue, ^() {
      id<MTLComputeCommandEncoder> encoder =
          [commandBuffer computeCommandEncoder];
      TORCH_CHECK(encoder, "Failed to create compute command encoder");

      [encoder setComputePipelineState:pso];
      [encoder setBuffer:getMTLBufferStorage(input)
                  offset:input.storage_offset() * input.element_size()
                 atIndex:0];
      [encoder setBuffer:getMTLBufferStorage(out)
                  offset:out.storage_offset() * out.element_size()
                 atIndex:1];

      NSUInteger numThreads = input.numel();
      NSUInteger threadGroupSize =
          std::min<NSUInteger>(pso.maxTotalThreadsPerThreadgroup, numThreads);
      [encoder dispatchThreads:MTLSizeMake(numThreads, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(threadGroupSize, 1, 1)];

      [encoder endEncoding];

      torch::mps::commit();
    });
  }
}

} // namespace

void scale(torch::Tensor &out, torch::Tensor const &input) {
  dispatch_elementwise("scale_kernel", out, input);
}

void shift(torch::Tensor &out, torch::Tensor const &input) {
  dispatch_elementwise("shift_kernel", out, input);
}
