import shutil
import subprocess

import pytest

from jax_ffi_gen.generator import create_ffi_call, env
from jax_ffi_gen.parse import FunctionInfo, TemplateParamInfo


def make_function(**kwargs):
    return FunctionInfo(
        name="Example", par={}, platform="cpu",
        template_par={"p": TemplateParamInfo(type="int", name="p", instances=(3, 5, 7))},
        **kwargs,
    )


def test_guard_receives_only_filtered_original_values_once_per_render():
    calls = []

    def guard(*, p):
        calls.append(p)
        return f"ORDER_ENABLED({p})"

    fn = make_function(template_filter=lambda p: p != 7, template_guard=guard)
    code = create_ffi_call(fn)
    assert calls == [3, 5]
    for p in calls:
        assert code.count(f"#if ORDER_ENABLED({p})") == 2
    assert "ORDER_ENABLED(7)" not in code


@pytest.mark.parametrize("value,error", [(True, TypeError), (None, TypeError),
                                        ("", ValueError), ("  ", ValueError),
                                        ("1\n#endif", ValueError), ("1\r", ValueError)])
def test_invalid_guard(value, error):
    with pytest.raises(error, match="Template guard for Example"):
        create_ffi_call(make_function(template_guard=lambda **_: value))


@pytest.mark.parametrize("is_kernel", [False, True])
@pytest.mark.parametrize("enabled", [0, 3, 5, 7])
def test_compiled_dispatch_excludes_disabled_instantiations(tmp_path, is_kernel, enabled):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    fn = make_function(is_kernel=is_kernel,
                       template_guard=lambda p: f"ORDER_ENABLED({p})")
    # Exercise the actual dispatch template without requiring CUDA or JAX headers.
    dispatch = env.get_template("template_instancing.j2").render(f=fn)
    source = tmp_path / "dispatch.cc"
    source.write_text(r'''
#include <map>
#include <tuple>
#include <string>
#include <cassert>
#define ORDER_ENABLED(p) ((p) == ENABLED)
namespace ffi { struct Error {
    static std::string Internal(const char* message) { return message; }
}; }
template<int p> void Example() {
    static_assert(p == ENABLED, "disabled specialization was instantiated");
}
using ExampleDispatchFn = void (*)();
template<int p> void ExampleDispatchWrapper() { Example<p>(); }
std::string dispatch(int p) {
''' + dispatch + r'''
    assert(instance != nullptr);
    return "ok";
}
int main() {
    for (int p : {3, 5, 7}) {
        const auto result = dispatch(p);
        if (p == ENABLED) {
            assert(result == "ok");
        } else {
            assert(result.find("Unsupported template parameter combination") != std::string::npos);
            for (int q : {3, 5, 7}) {
                const bool listed = result.find("(" + std::to_string(q) + ")") != std::string::npos;
                assert(listed == (q == ENABLED));
            }
        }
    }
}
''')
    binary = tmp_path / "dispatch"
    subprocess.run([compiler, "-std=c++17", f"-DENABLED={enabled}", str(source),
                    "-o", str(binary)], check=True, capture_output=True, text=True)
    subprocess.run([str(binary)], check=True, capture_output=True, text=True)
