import kernels
import mlx.core as mx
import pytest

relu = kernels.get_kernel("kernels-test/relu-mlx", version=1)


@pytest.mark.kernels_ci
def test_relu():
    x = mx.random.normal((1024, 1024))
    assert mx.array_equal(relu.relu(x), mx.maximum(x, 0))


@pytest.mark.kernels_ci
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_relu_torch(dtype):
    torch = pytest.importorskip("torch")
    dtype = getattr(torch, dtype)

    x = torch.randn(1024, 1024, dtype=dtype)
    out = relu.relu_torch(x)
    assert isinstance(out, torch.Tensor)
    assert torch.equal(out, torch.relu(x))
    assert torch.equal(getattr(torch.ops, relu._ops._OPS_NAME).relu(x), torch.relu(x))


@pytest.mark.kernels_ci
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_relu_torch_opcheck(dtype):
    torch = pytest.importorskip("torch")
    dtype = getattr(torch, dtype)

    # Use a differentiable input, so that opcheck also covers autograd.
    x = torch.randn(32, 32, dtype=dtype, requires_grad=True)
    torch.library.opcheck(getattr(torch.ops, relu._ops._OPS_NAME).relu, (x,))


@pytest.mark.kernels_ci
def test_relu_torch_fake():
    torch = pytest.importorskip("torch")
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x = torch.randn(8, 16)
        out = getattr(torch.ops, relu._ops._OPS_NAME).relu(x)
    assert out.shape == x.shape
    assert out.dtype == x.dtype


@pytest.mark.kernels_ci
def test_relu_torch_autograd():
    torch = pytest.importorskip("torch")

    x = torch.randn(64, 64, requires_grad=True)
    relu.relu_torch(x).sum().backward()
    expected = (x > 0).to(x.dtype)
    assert torch.equal(x.grad, expected)
