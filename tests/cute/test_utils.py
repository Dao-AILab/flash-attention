"""Unit tests for flash_attn.cute.utils module."""

import functools
import hashlib
import inspect

import cutlass.cute as cute

from flash_attn.cute import utils as cute_utils
from flash_attn.cute.utils import hash_callable


def with_positional_default(value):
    def inner(arg=value):
        return arg

    return inner


def with_keyword_default(value):
    def inner(*, arg=value):
        return arg

    return inner


class TestHashCallable:
    """Tests for hash_callable function."""

    def test_returns_cute_hash_when_set_on_function(self):
        """hash_callable should return __cute_hash__ immediately when set on function."""

        def my_func():
            pass

        my_func.__cute_hash__ = "precomputed-hash-123"

        result = hash_callable(my_func)
        assert result == "precomputed-hash-123"

    def test_returns_cute_hash_from_wrapped_function(self):
        """hash_callable should check __wrapped__ for __cute_hash__."""

        def inner_func():
            pass

        inner_func.__cute_hash__ = "inner-hash-456"

        # Simulate a decorator that sets __wrapped__
        @functools.wraps(inner_func)
        def wrapper_func():
            return inner_func()

        result = hash_callable(wrapper_func)
        assert result == "inner-hash-456"

    def test_prefers_wrapper_cute_hash_over_wrapped(self):
        """When both wrapper and wrapped have __cute_hash__, prefer wrapper."""

        def inner_func():
            pass

        inner_func.__cute_hash__ = "inner-hash"

        @functools.wraps(inner_func)
        def wrapper_func():
            return inner_func()

        wrapper_func.__cute_hash__ = "wrapper-hash"

        result = hash_callable(wrapper_func)
        assert result == "wrapper-hash"

    def test_fallback_to_source_hashing(self):
        """hash_callable should fall back to source hashing when no __cute_hash__."""

        def my_func():
            return 42

        result = hash_callable(my_func)
        # Should return a hex string (SHA256 hash)
        assert isinstance(result, str)
        assert len(result) == 64  # SHA256 produces 64 hex chars

    def test_same_function_produces_same_hash(self):
        """Same function should produce consistent hash."""

        def my_func():
            return 42

        hash1 = hash_callable(my_func)
        hash2 = hash_callable(my_func)
        assert hash1 == hash2

    def test_different_functions_produce_different_hashes(self):
        """Different functions should produce different hashes."""

        def func_a():
            return 1

        def func_b():
            return 2

        hash_a = hash_callable(func_a)
        hash_b = hash_callable(func_b)
        assert hash_a != hash_b

    def test_fast_path_skips_expensive_hashing(self):
        """When __cute_hash__ is set, expensive operations should be skipped."""

        def my_func():
            pass

        my_func.__cute_hash__ = "fast-hash"

        # Mock at module level since we loaded it directly
        original_getsource = cute_utils.inspect.getsource
        call_tracker = {"getsource": 0, "sha256": 0}

        def tracking_getsource(*args, **kwargs):
            call_tracker["getsource"] += 1
            return original_getsource(*args, **kwargs)

        original_sha256 = cute_utils.hashlib.sha256

        def tracking_sha256(*args, **kwargs):
            call_tracker["sha256"] += 1
            return original_sha256(*args, **kwargs)

        cute_utils.inspect.getsource = tracking_getsource
        cute_utils.hashlib.sha256 = tracking_sha256
        try:
            result = hash_callable(my_func)
        finally:
            cute_utils.inspect.getsource = original_getsource
            cute_utils.hashlib.sha256 = original_sha256

        # Neither inspect.getsource nor hashlib.sha256 should be called
        assert call_tracker["getsource"] == 0, "getsource should not be called"
        assert call_tracker["sha256"] == 0, "sha256 should not be called"
        assert result == "fast-hash"

    def test_fast_path_on_wrapped_skips_expensive_hashing(self):
        """When __cute_hash__ is on __wrapped__, expensive operations should be skipped."""

        def inner_func():
            pass

        inner_func.__cute_hash__ = "wrapped-fast-hash"

        @functools.wraps(inner_func)
        def wrapper_func():
            return inner_func()

        # Mock at module level
        original_getsource = cute_utils.inspect.getsource
        call_tracker = {"getsource": 0, "sha256": 0}

        def tracking_getsource(*args, **kwargs):
            call_tracker["getsource"] += 1
            return original_getsource(*args, **kwargs)

        original_sha256 = cute_utils.hashlib.sha256

        def tracking_sha256(*args, **kwargs):
            call_tracker["sha256"] += 1
            return original_sha256(*args, **kwargs)

        cute_utils.inspect.getsource = tracking_getsource
        cute_utils.hashlib.sha256 = tracking_sha256
        try:
            result = hash_callable(wrapper_func)
        finally:
            cute_utils.inspect.getsource = original_getsource
            cute_utils.hashlib.sha256 = original_sha256

        assert call_tracker["getsource"] == 0, "getsource should not be called"
        assert call_tracker["sha256"] == 0, "sha256 should not be called"
        assert result == "wrapped-fast-hash"

    def test_vec_size_affects_hash(self):
        def mask_mod(_b, _h, q_idx, kv_idx):
            return q_idx >= kv_idx

        base_hash = hash_callable(mask_mod, set_cute_hash=False)
        mask_mod.__vec_size__ = 16
        vec16_hash = hash_callable(mask_mod, set_cute_hash=False)
        mask_mod.__vec_size__ = 32
        vec32_hash = hash_callable(mask_mod, set_cute_hash=False)

        assert base_hash != vec16_hash
        assert vec16_hash != vec32_hash

    def test_closure_values_affect_hash(self):
        """Functions with different closure values should have different hashes."""
        value1 = 10
        value2 = 20

        def make_func(val):
            def inner():
                return val

            return inner

        func1 = make_func(value1)
        func2 = make_func(value2)

        hash1 = hash_callable(func1)
        hash2 = hash_callable(func2)
        assert hash1 != hash2

    def test_positional_default_values_affect_hash(self):
        """Defaults can specialize generated callables without creating a closure."""
        func1 = with_positional_default(1)
        func1_equivalent = with_positional_default(1)
        func2 = with_positional_default(2)
        assert func1.__closure__ is None

        assert hash_callable(func1, set_cute_hash=False) == hash_callable(
            func1_equivalent, set_cute_hash=False
        )
        assert hash_callable(func1, set_cute_hash=False) != hash_callable(
            func2, set_cute_hash=False
        )

    def test_keyword_default_values_affect_hash(self):
        func1 = with_keyword_default(1)
        func1_equivalent = with_keyword_default(1)
        func2 = with_keyword_default(2)
        assert func1.__closure__ is None

        assert hash_callable(func1, set_cute_hash=False) == hash_callable(
            func1_equivalent, set_cute_hash=False
        )
        assert hash_callable(func1, set_cute_hash=False) != hash_callable(
            func2, set_cute_hash=False
        )


class TestHashCallableCapturedFunctions:
    """A captured Python function is keyed by its code, not by its address."""

    @staticmethod
    def _make_mask(threshold, strict=False):
        if strict:

            def keep(q_idx, kv_idx):
                return kv_idx < q_idx - threshold
        else:

            def keep(q_idx, kv_idx):
                return kv_idx <= q_idx - threshold

        def mask_mod(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
            return keep(q_idx, kv_idx)

        return mask_mod

    def test_new_helper_object_same_code_same_hash(self):
        mask_a, mask_b = self._make_mask(3), self._make_mask(3)
        assert (
            mask_a.__closure__[0].cell_contents
            is not mask_b.__closure__[0].cell_contents
        )
        assert hash_callable(mask_a) == hash_callable(mask_b)
        assert hash_callable(mask_a) != hash_callable(self._make_mask(4))

    def test_helper_code_affects_hash(self):
        assert hash_callable(self._make_mask(3)) != hash_callable(
            self._make_mask(3, strict=True)
        )

    def test_helper_as_default_keyed_by_code(self):
        def make(strict):
            helper = self._make_mask(3, strict)
            return lambda q_idx, kv_idx, keep=helper: keep(
                0, 0, q_idx, kv_idx, None, None
            )

        assert hash_callable(make(False)) == hash_callable(make(False))
        assert hash_callable(make(False)) != hash_callable(make(True))

    def test_cycle_terminates(self):
        def make():
            def even(n):
                return n == 0 or odd(n - 1)

            def odd(n):
                return n != 0 and even(n - 1)

            return even

        assert hash_callable(make()) == hash_callable(make())

    def test_cute_jit_helper_rebuilt_per_call_same_hash(self):
        def make(threshold):
            @cute.jit
            def keep(q_idx, kv_idx):
                return kv_idx <= q_idx - threshold

            @cute.jit
            def mask_mod(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
                return keep(q_idx, kv_idx)

            return mask_mod

        mask_a, mask_b = make(3), make(3)  # both alive: two helper addresses
        assert hash_callable(mask_a) == hash_callable(mask_b)
        assert hash_callable(mask_a) != hash_callable(make(4))

    def test_helper_captured_value_keyed_at_same_address(self):
        # One helper object, so the address is the same by construction; only what it
        # captures changes. Stands for a helper allocated at a freed helper's address.
        mask = self._make_mask(3)
        helper = mask.__closure__[0].cell_contents
        key = hash_callable(mask, set_cute_hash=False)
        helper.__closure__[0].cell_contents = 4
        assert hash_callable(mask, set_cute_hash=False) != key

    def test_defaults_without_captured_function_keep_key(self):
        """Without a captured function the key is built as before: repr of the defaults."""
        for func in (with_positional_default(3), with_keyword_default(3)):
            hasher = hashlib.sha256(inspect.getsource(func).encode())
            for attr in ("__defaults__", "__kwdefaults__"):
                if getattr(func, attr) is not None:
                    hasher.update(attr.encode() + repr(getattr(func, attr)).encode())
            assert cute_utils._compute_base_hash(func) == hasher.hexdigest()


class TestHashCallableIntegration:
    """Integration tests for hash_callable with flash attention."""

    def test_repeated_calls_use_cached_hash(self):
        """Repeated calls with same score_mod should use cached/fast hash path."""

        def score_mod(tSrS_ssa, b_idx, h_idx, q_idx, kv_idx, aux_tensors):
            return tSrS_ssa

        # Set __cute_hash__ to simulate Inductor-generated code
        score_mod.__cute_hash__ = "inductor-generated-hash"

        original_getsource = cute_utils.inspect.getsource
        call_count = [0]  # Use list for mutable counter in nested function

        def counting_getsource(*args, **kwargs):
            call_count[0] += 1
            return original_getsource(*args, **kwargs)

        cute_utils.inspect.getsource = counting_getsource
        try:
            # Call hash_callable multiple times
            hash1 = hash_callable(score_mod)
            hash2 = hash_callable(score_mod)
            hash3 = hash_callable(score_mod)
        finally:
            cute_utils.inspect.getsource = original_getsource

        # getsource should never be called because __cute_hash__ is set
        assert call_count[0] == 0, f"getsource was called {call_count[0]} times"
        assert hash1 == hash2 == hash3 == "inductor-generated-hash"
