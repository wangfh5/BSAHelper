# Tests of the helpers copied from DataProcessforDQMC (a5dc1c1). The format_value_error and
# 3-argument compute_cr_m2_covariance cases are migrated verbatim from its
# test/statistics_format_value_error_test.jl and test/statistics_covariance_test.jl.
using Test
using BSAHelper.StatUtils: iqr_fence_filter, round_error, format_value_error, compute_cr_m2_covariance

@testset "StatUtils (from DataProcessforDQMC a5dc1c1)" begin
    @testset "not exported" begin
        for name in (:iqr_fence_filter, :round_error, :format_value_error, :compute_cr_m2_covariance)
            @test !(name in names(BSAHelper))
        end
    end

    @testset "format_value_error examples" begin
        @test format_value_error(2.36738, 0.0023) == ("2.367e+00", "0.003e0")
        @test format_value_error(2367.38, 23, 2) == ("2.367e+03", "0.023e3")
        @test format_value_error(2.36738, 0.0023; format=:decimal) == ("2.367", "0.003")
        @test format_value_error(2367.38, 23; format=:decimal) == ("2370", "30")

        # Regression: error==0 should NOT round value to integer (e.g. 0.5 -> 0)
        @test format_value_error(0.5, 0.0) == ("5e-01", "0e-1")
        @test format_value_error(0.5, 0.0; format=:decimal) == ("0.5", "0")

        # Rounding up that carries into the next decade keeps the decimal place of the
        # unrounded error (PDG convention), with value precision aligned
        val_str, err_str = format_value_error(0.7012047252570854, 0.009466208599346684; format=:decimal)
        @test val_str == "0.701"
        @test err_str == "0.010"
        @test format_value_error(1.336759, 0.000979; format=:decimal) == ("1.3368", "0.0010")
        @test format_value_error(0.358305, 0.009802, 1; format=:decimal) == ("0.358", "0.010")
        @test format_value_error(1.336759, 0.000979) == ("1.3368e+00", "0.0010e0")
        # Two significant digits: 0.0996 -> 0.10 carries, shown as 0.100
        @test format_value_error(0.81, 0.0996, 2; format=:decimal) == ("0.810", "0.100")
        # No carry: unchanged
        @test format_value_error(1.3377, 0.00081, 1; format=:decimal) == ("1.3377", "0.0009")

        # Order-of-magnitude quoting (error_sig_digits=0): the error rounds up to the
        # position above its leading digit, and value precision stays aligned
        @test format_value_error(5.423756758475438, 0.0069434274377905714, 0; format=:decimal) == ("5.42", "0.01")
        # Idempotent for an error already sitting on a power of ten
        @test format_value_error(5.423756758475438, 0.01, 0; format=:decimal) == ("5.42", "0.01")
        # Scientific format
        @test format_value_error(5.423756758475438, 0.01, 0) == ("5.42e+00", "0.01e0")
    end

    @testset "compute_cr_m2_covariance" begin
        @testset "3-parameter version (scaled values)" begin
            # Test 1: Basic calculation
            # scaled_m2=1.0, scaled_error=0.05, cr=0.5
            # σ_xy = 1.0 * (1-0.5) * (0.05/1.0)^2 = 0.00125
            result = compute_cr_m2_covariance(1.0, 0.05, 0.5)
            @test haskey(result, :covariance)
            @test !haskey(result, :scaled_m2)  # 3-param version doesn't return components
            @test isapprox(result.covariance, 0.00125; atol=1e-10)

            # Test 2: Zero error case
            result = compute_cr_m2_covariance(1.0, 0.0, 0.5)
            @test result.covariance == 0.0

            # Test 3: Edge case - cr=1
            result = compute_cr_m2_covariance(1.0, 0.05, 1.0)
            @test result.covariance == 0.0

            # Test 4: Edge case - cr=0
            result = compute_cr_m2_covariance(1.0, 0.05, 0.0)
            expected = 1.0 * 1.0 * (0.05/1.0)^2
            @test isapprox(result.covariance, expected; atol=1e-10)

            # Test 5: Input validation
            @test_throws AssertionError compute_cr_m2_covariance(-1.0, 0.05, 0.5)
            @test_throws AssertionError compute_cr_m2_covariance(1.0, -0.05, 0.5)
        end
    end

    @testset "round_error" begin
        # expected values are the outputs of DataProcessforDQMC a5dc1c1
        @test round_error(0.0023456, 0.0002) == (0.003, 1)           # sig digits = order(err) - order(err of err), rounded up
        @test round_error(0.0023456, 0.0) == (0.0023456, -1)         # zero error of error: unchanged
        @test round_error(0.0099, 0.002) == (0.01, 0)                # same order: quoted by order of magnitude
        @test round_error(0.0099, 0.0002) == (0.01, 1)               # rounding up carries into the next decade
        @test round_error(23456, 2345) == (30000, 1)                 # Int method
        @test round_error(0.0023 + 0.12im, 0.0002 + 0.01im) == (0.003 + 0.2im, (1, 1))
    end

    @testset "iqr_fence_filter" begin
        v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 1000.0, -1000.0]
        r = iqr_fence_filter(v; k = 10.0, min_n = 8)
        @test r.filtered == v[1:8] && r.removed_min == 1 && r.removed_max == 1
        @test r.keep == [trues(8); false; false]
        short = iqr_fence_filter([1.0, NaN, 1e9]; min_n = 5)            # too few finite values: keep the finite ones
        @test short.keep == [true, false, true] && short.removed_min == 0
        flat = iqr_fence_filter(fill(2.0, 10); min_n = 5)                # zero IQR: keep all
        @test all(flat.keep)
        @test_throws ArgumentError iqr_fence_filter(collect(1.0:10.0); k = -1.0)
    end
end
