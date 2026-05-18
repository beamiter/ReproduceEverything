module @reactant_Main.va... attributes {mhlo.num_partitions = 1 : i64, mhlo.num_replicas = 1 : i64} {
  func.func @main(%arg0: tensor<4xf32> {enzymexla.memory_effects = []}, %arg1: tensor<4x128xf32> {enzymexla.memory_effects = []}, %arg2: tensor<128xf32> {enzymexla.memory_effects = []}, %arg3: tensor<128x128xf64> {enzymexla.memory_effects = []}, %arg4: tensor<128x128xf64> {enzymexla.memory_effects = []}, %arg5: tensor<128xf64> {enzymexla.memory_effects = []}, %arg6: tensor<128xf64> {enzymexla.memory_effects = []}, %arg7: tensor<128x51xf64> {enzymexla.memory_effects = []}, %arg8: tensor<128x51xf64> {enzymexla.memory_effects = []}, %arg9: tensor<51xf64> {enzymexla.memory_effects = []}, %arg10: tensor<51xf64> {enzymexla.memory_effects = []}, %arg11: tensor<128x128xf64> {enzymexla.memory_effects = []}, %arg12: tensor<128x128xf64> {enzymexla.memory_effects = []}, %arg13: tensor<128xf64> {enzymexla.memory_effects = []}, %arg14: tensor<128xf64> {enzymexla.memory_effects = []}, %arg15: tensor<128x102xf64> {enzymexla.memory_effects = []}, %arg16: tensor<128x102xf64> {enzymexla.memory_effects = []}, %arg17: tensor<102xf64> {enzymexla.memory_effects = []}, %arg18: tensor<102xf64> {enzymexla.memory_effects = []}) -> tensor<1x2x51xf64> attributes {enzymexla.memory_effects = []} {
    %cst = stablehlo.constant dense<1.99999988> : tensor<102xf32>
    %cst_0 = stablehlo.constant dense<1.99999988> : tensor<51xf32>
    %cst_1 = stablehlo.constant dense<1.99999988> : tensor<128xf32>
    %cst_2 = stablehlo.constant dense<0xFFF0000000000000> : tensor<f64>
    %cst_3 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %cst_4 = stablehlo.constant dense<1.41421354> : tensor<102xf32>
    %cst_5 = stablehlo.constant dense<0.99999994> : tensor<102xf32>
    %cst_6 = stablehlo.constant dense<-0.99999994> : tensor<102xf32>
    %cst_7 = stablehlo.constant dense<1.000000e+00> : tensor<102xf32>
    %c = stablehlo.constant dense<1065353216> : tensor<102xui32>
    %c_8 = stablehlo.constant dense<9> : tensor<102xui32>
    %c_9 = stablehlo.constant dense<[2303720693527655593, 16596601171880106614]> : tensor<2xui64>
    %c_10 = stablehlo.constant dense<[8638680778694657178, 2168952245957166130]> : tensor<2xui64>
    %cst_11 = stablehlo.constant dense<1.41421354> : tensor<51xf32>
    %cst_12 = stablehlo.constant dense<0.99999994> : tensor<51xf32>
    %cst_13 = stablehlo.constant dense<-0.99999994> : tensor<51xf32>
    %cst_14 = stablehlo.constant dense<1.000000e+00> : tensor<51xf32>
    %c_15 = stablehlo.constant dense<1065353216> : tensor<51xui32>
    %c_16 = stablehlo.constant dense<9> : tensor<51xui32>
    %c_17 = stablehlo.constant dense<[11030910722046824737, 14106865632039901435]> : tensor<2xui64>
    %cst_18 = stablehlo.constant dense<1.41421354> : tensor<128xf32>
    %cst_19 = stablehlo.constant dense<0.99999994> : tensor<128xf32>
    %cst_20 = stablehlo.constant dense<-0.99999994> : tensor<128xf32>
    %cst_21 = stablehlo.constant dense<1.000000e+00> : tensor<128xf32>
    %c_22 = stablehlo.constant dense<1065353216> : tensor<128xui32>
    %c_23 = stablehlo.constant dense<9> : tensor<128xui32>
    %c_24 = stablehlo.constant dense<[16267958947218542430, 14412544521467530053]> : tensor<2xui64>
    %cst_25 = stablehlo.constant dense<5.000000e-01> : tensor<51x1x1xf64>
    %cst_26 = stablehlo.constant dense<0.000000e+00> : tensor<128xf32>
    %cst_27 = stablehlo.constant dense<0.000000e+00> : tensor<128xf64>
    %0 = stablehlo.transpose %arg3, dims = [1, 0] : (tensor<128x128xf64>) -> tensor<128x128xf64>
    %1 = stablehlo.transpose %arg4, dims = [1, 0] : (tensor<128x128xf64>) -> tensor<128x128xf64>
    %2 = stablehlo.transpose %arg7, dims = [1, 0] : (tensor<128x51xf64>) -> tensor<51x128xf64>
    %3 = stablehlo.transpose %arg8, dims = [1, 0] : (tensor<128x51xf64>) -> tensor<51x128xf64>
    %4 = stablehlo.transpose %arg11, dims = [1, 0] : (tensor<128x128xf64>) -> tensor<128x128xf64>
    %5 = stablehlo.transpose %arg12, dims = [1, 0] : (tensor<128x128xf64>) -> tensor<128x128xf64>
    %6 = stablehlo.transpose %arg15, dims = [1, 0] : (tensor<128x102xf64>) -> tensor<102x128xf64>
    %7 = stablehlo.transpose %arg16, dims = [1, 0] : (tensor<128x102xf64>) -> tensor<102x128xf64>
    %8 = stablehlo.dot_general %arg1, %arg0, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<4x128xf32>, tensor<4xf32>) -> tensor<128xf32>
    %9 = stablehlo.add %8, %arg2 : tensor<128xf32>
    %10 = stablehlo.maximum %9, %cst_26 : tensor<128xf32>
    %output_state, %output = stablehlo.rng_bit_generator %c_24, algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<128xui32>)
    %11 = stablehlo.shift_right_logical %output, %c_23 : tensor<128xui32>
    %12 = stablehlo.or %11, %c_22 : tensor<128xui32>
    %13 = stablehlo.bitcast_convert %12 : (tensor<128xui32>) -> tensor<128xf32>
    %14 = stablehlo.subtract %13, %cst_21 : tensor<128xf32>
    %15 = stablehlo.multiply %14, %cst_1 : tensor<128xf32>
    %16 = stablehlo.add %15, %cst_20 : tensor<128xf32>
    %17 = stablehlo.clamp %cst_20, %16, %cst_19 : tensor<128xf32>
    %18 = chlo.erf_inv %17 {enzymexla.non_negative = [#enzymexla<guaranteed NOTGUARANTEED>]} : tensor<128xf32> -> tensor<128xf32>
    %19 = stablehlo.multiply %18, %cst_18 {enzymexla.non_negative = [#enzymexla<guaranteed NOTGUARANTEED>]} : tensor<128xf32>
    %20 = stablehlo.sign %19 : tensor<128xf32>
    %21 = stablehlo.abs %19 : tensor<128xf32>
    %22 = stablehlo.sqrt %21 : tensor<128xf32>
    %23 = stablehlo.multiply %20, %22 : tensor<128xf32>
    %output_state_28, %output_29 = stablehlo.rng_bit_generator %output_state, algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<128xui32>)
    %24 = stablehlo.shift_right_logical %output_29, %c_23 : tensor<128xui32>
    %25 = stablehlo.or %24, %c_22 : tensor<128xui32>
    %26 = stablehlo.bitcast_convert %25 : (tensor<128xui32>) -> tensor<128xf32>
    %27 = stablehlo.subtract %26, %cst_21 : tensor<128xf32>
    %28 = stablehlo.multiply %27, %cst_1 : tensor<128xf32>
    %29 = stablehlo.add %28, %cst_20 : tensor<128xf32>
    %30 = stablehlo.clamp %cst_20, %29, %cst_19 : tensor<128xf32>
    %31 = chlo.erf_inv %30 {enzymexla.non_negative = [#enzymexla<guaranteed NOTGUARANTEED>]} : tensor<128xf32> -> tensor<128xf32>
    %32 = stablehlo.multiply %31, %cst_18 {enzymexla.non_negative = [#enzymexla<guaranteed NOTGUARANTEED>]} : tensor<128xf32>
    %33 = stablehlo.sign %32 : tensor<128xf32>
    %34 = stablehlo.abs %32 : tensor<128xf32>
    %35 = stablehlo.sqrt %34 : tensor<128xf32>
    %36 = stablehlo.multiply %33, %35 : tensor<128xf32>
    %37 = stablehlo.broadcast_in_dim %36, dims = [0] : (tensor<128xf32>) -> tensor<128x128xf32>
    %38 = stablehlo.broadcast_in_dim %23, dims = [1] : (tensor<128xf32>) -> tensor<128x128xf32>
    %39 = stablehlo.multiply %37, %38 : tensor<128x128xf32>
    %40 = stablehlo.convert %39 : (tensor<128x128xf32>) -> tensor<128x128xf64>
    %41 = stablehlo.multiply %1, %40 : tensor<128x128xf64>
    %42 = stablehlo.add %0, %41 : tensor<128x128xf64>
    %43 = stablehlo.convert %36 : (tensor<128xf32>) -> tensor<128xf64>
    %44 = stablehlo.multiply %arg6, %43 : tensor<128xf64>
    %45 = stablehlo.add %arg5, %44 : tensor<128xf64>
    %46 = stablehlo.convert %10 : (tensor<128xf32>) -> tensor<128xf64>
    %47 = stablehlo.dot_general %42, %46, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x128xf64>, tensor<128xf64>) -> tensor<128xf64>
    %48 = stablehlo.add %47, %45 : tensor<128xf64>
    %49 = stablehlo.maximum %48, %cst_27 : tensor<128xf64>
    %output_state_30, %output_31 = stablehlo.rng_bit_generator %c_17, algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<128xui32>)
    %50 = stablehlo.shift_right_logical %output_31, %c_23 : tensor<128xui32>
    %51 = stablehlo.or %50, %c_22 : tensor<128xui32>
    %52 = stablehlo.bitcast_convert %51 : (tensor<128xui32>) -> tensor<128xf32>
    %53 = stablehlo.subtract %52, %cst_21 : tensor<128xf32>
    %54 = stablehlo.multiply %53, %cst_1 : tensor<128xf32>
    %55 = stablehlo.add %54, %cst_20 : tensor<128xf32>
    %56 = stablehlo.clamp %cst_20, %55, %cst_19 : tensor<128xf32>
    %57 = chlo.erf_inv %56 {enzymexla.non_negative = [#enzymexla<guaranteed NOTGUARANTEED>]} : tensor<128xf32> -> tensor<128xf32>
    %58 = stablehlo.multiply %57, %cst_18 {enzymexla.non_negative = [#enzymexla<guaranteed NOTGUARANTEED>]} : tensor<128xf32>
    %59 = stablehlo.sign %58 : tensor<128xf32>
    %60 = stablehlo.abs %58 : tensor<128xf32>
    %61 = stablehlo.sqrt %60 : tensor<128xf32>
    %62 = stablehlo.multiply %59, %61 : tensor<128xf32>
    %output_state_32, %output_33 = stablehlo.rng_bit_generator %output_state_30, algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<51xui32>)
    %63 = stablehlo.shift_right_logical %output_33, %c_16 : tensor<51xui32>
    %64 = stablehlo.or %63, %c_15 : tensor<51xui32>
    %65 = stablehlo.bitcast_convert %64 : (tensor<51xui32>) -> tensor<51xf32>
    %66 = stablehlo.subtract %65, %cst_14 : tensor<51xf32>
    %67 = stablehlo.multiply %66, %cst_0 : tensor<51xf32>
    %68 = stablehlo.add %67, %cst_13 : tensor<51xf32>
    %69 = stablehlo.clamp %cst_13, %68, %cst_12 : tensor<51xf32>
    %70 = chlo.erf_inv %69 {enzymexla.non_negative = [#enzymexla<guaranteed NOTGUARANTEED>]} : tensor<51xf32> -> tensor<51xf32>
    %71 = stablehlo.multiply %70, %cst_11 {enzymexla.non_negative = [#enzymexla<guaranteed NOTGUARANTEED>]} : tensor<51xf32>
    %72 = stablehlo.sign %71 : tensor<51xf32>
    %73 = stablehlo.abs %71 : tensor<51xf32>
    %74 = stablehlo.sqrt %73 : tensor<51xf32>
    %75 = stablehlo.multiply %72, %74 : tensor<51xf32>
    %76 = stablehlo.broadcast_in_dim %75, dims = [0] : (tensor<51xf32>) -> tensor<51x128xf32>
    %77 = stablehlo.broadcast_in_dim %62, dims = [1] : (tensor<128xf32>) -> tensor<51x128xf32>
    %78 = stablehlo.multiply %76, %77 : tensor<51x128xf32>
    %79 = stablehlo.convert %78 : (tensor<51x128xf32>) -> tensor<51x128xf64>
    %80 = stablehlo.multiply %3, %79 : tensor<51x128xf64>
    %81 = stablehlo.add %2, %80 : tensor<51x128xf64>
    %82 = stablehlo.convert %75 : (tensor<51xf32>) -> tensor<51xf64>
    %83 = stablehlo.multiply %arg10, %82 : tensor<51xf64>
    %84 = stablehlo.add %arg9, %83 : tensor<51xf64>
    %85 = stablehlo.dot_general %81, %49, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<51x128xf64>, tensor<128xf64>) -> tensor<51xf64>
    %86 = stablehlo.add %85, %84 : tensor<51xf64>
    %output_state_34, %output_35 = stablehlo.rng_bit_generator %c_10, algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<128xui32>)
    %87 = stablehlo.shift_right_logical %output_35, %c_23 : tensor<128xui32>
    %88 = stablehlo.or %87, %c_22 : tensor<128xui32>
    %89 = stablehlo.bitcast_convert %88 : (tensor<128xui32>) -> tensor<128xf32>
    %90 = stablehlo.subtract %89, %cst_21 : tensor<128xf32>
    %91 = stablehlo.multiply %90, %cst_1 : tensor<128xf32>
    %92 = stablehlo.add %91, %cst_20 : tensor<128xf32>
    %93 = stablehlo.clamp %cst_20, %92, %cst_19 : tensor<128xf32>
    %94 = chlo.erf_inv %93 {enzymexla.non_negative = [#enzymexla<guaranteed NOTGUARANTEED>]} : tensor<128xf32> -> tensor<128xf32>
    %95 = stablehlo.multiply %94, %cst_18 {enzymexla.non_negative = [#enzymexla<guaranteed NOTGUARANTEED>]} : tensor<128xf32>
    %96 = stablehlo.sign %95 : tensor<128xf32>
    %97 = stablehlo.abs %95 : tensor<128xf32>
    %98 = stablehlo.sqrt %97 : tensor<128xf32>
    %99 = stablehlo.multiply %96, %98 : tensor<128xf32>
    %output_state_36, %output_37 = stablehlo.rng_bit_generator %output_state_34, algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<128xui32>)
    %100 = stablehlo.shift_right_logical %output_37, %c_23 : tensor<128xui32>
    %101 = stablehlo.or %100, %c_22 : tensor<128xui32>
    %102 = stablehlo.bitcast_convert %101 : (tensor<128xui32>) -> tensor<128xf32>
    %103 = stablehlo.subtract %102, %cst_21 : tensor<128xf32>
    %104 = stablehlo.multiply %103, %cst_1 : tensor<128xf32>
    %105 = stablehlo.add %104, %cst_20 : tensor<128xf32>
    %106 = stablehlo.clamp %cst_20, %105, %cst_19 : tensor<128xf32>
    %107 = chlo.erf_inv %106 {enzymexla.non_negative = [#enzymexla<guaranteed NOTGUARANTEED>]} : tensor<128xf32> -> tensor<128xf32>
    %108 = stablehlo.multiply %107, %cst_18 {enzymexla.non_negative = [#enzymexla<guaranteed NOTGUARANTEED>]} : tensor<128xf32>
    %109 = stablehlo.sign %108 : tensor<128xf32>
    %110 = stablehlo.abs %108 : tensor<128xf32>
    %111 = stablehlo.sqrt %110 : tensor<128xf32>
    %112 = stablehlo.multiply %109, %111 : tensor<128xf32>
    %113 = stablehlo.broadcast_in_dim %112, dims = [0] : (tensor<128xf32>) -> tensor<128x128xf32>
    %114 = stablehlo.broadcast_in_dim %99, dims = [1] : (tensor<128xf32>) -> tensor<128x128xf32>
    %115 = stablehlo.multiply %113, %114 : tensor<128x128xf32>
    %116 = stablehlo.convert %115 : (tensor<128x128xf32>) -> tensor<128x128xf64>
    %117 = stablehlo.multiply %5, %116 : tensor<128x128xf64>
    %118 = stablehlo.add %4, %117 : tensor<128x128xf64>
    %119 = stablehlo.convert %112 : (tensor<128xf32>) -> tensor<128xf64>
    %120 = stablehlo.multiply %arg14, %119 : tensor<128xf64>
    %121 = stablehlo.add %arg13, %120 : tensor<128xf64>
    %122 = stablehlo.dot_general %118, %46, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x128xf64>, tensor<128xf64>) -> tensor<128xf64>
    %123 = stablehlo.add %122, %121 : tensor<128xf64>
    %124 = stablehlo.maximum %123, %cst_27 : tensor<128xf64>
    %output_state_38, %output_39 = stablehlo.rng_bit_generator %c_9, algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<128xui32>)
    %125 = stablehlo.shift_right_logical %output_39, %c_23 : tensor<128xui32>
    %126 = stablehlo.or %125, %c_22 : tensor<128xui32>
    %127 = stablehlo.bitcast_convert %126 : (tensor<128xui32>) -> tensor<128xf32>
    %128 = stablehlo.subtract %127, %cst_21 : tensor<128xf32>
    %129 = stablehlo.multiply %128, %cst_1 : tensor<128xf32>
    %130 = stablehlo.add %129, %cst_20 : tensor<128xf32>
    %131 = stablehlo.clamp %cst_20, %130, %cst_19 : tensor<128xf32>
    %132 = chlo.erf_inv %131 {enzymexla.non_negative = [#enzymexla<guaranteed NOTGUARANTEED>]} : tensor<128xf32> -> tensor<128xf32>
    %133 = stablehlo.multiply %132, %cst_18 {enzymexla.non_negative = [#enzymexla<guaranteed NOTGUARANTEED>]} : tensor<128xf32>
    %134 = stablehlo.sign %133 : tensor<128xf32>
    %135 = stablehlo.abs %133 : tensor<128xf32>
    %136 = stablehlo.sqrt %135 : tensor<128xf32>
    %137 = stablehlo.multiply %134, %136 : tensor<128xf32>
    %output_state_40, %output_41 = stablehlo.rng_bit_generator %output_state_38, algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<102xui32>)
    %138 = stablehlo.shift_right_logical %output_41, %c_8 : tensor<102xui32>
    %139 = stablehlo.or %138, %c : tensor<102xui32>
    %140 = stablehlo.bitcast_convert %139 : (tensor<102xui32>) -> tensor<102xf32>
    %141 = stablehlo.subtract %140, %cst_7 : tensor<102xf32>
    %142 = stablehlo.multiply %141, %cst : tensor<102xf32>
    %143 = stablehlo.add %142, %cst_6 : tensor<102xf32>
    %144 = stablehlo.clamp %cst_6, %143, %cst_5 : tensor<102xf32>
    %145 = chlo.erf_inv %144 {enzymexla.non_negative = [#enzymexla<guaranteed NOTGUARANTEED>]} : tensor<102xf32> -> tensor<102xf32>
    %146 = stablehlo.multiply %145, %cst_4 {enzymexla.non_negative = [#enzymexla<guaranteed NOTGUARANTEED>]} : tensor<102xf32>
    %147 = stablehlo.sign %146 : tensor<102xf32>
    %148 = stablehlo.abs %146 : tensor<102xf32>
    %149 = stablehlo.sqrt %148 : tensor<102xf32>
    %150 = stablehlo.multiply %147, %149 : tensor<102xf32>
    %151 = stablehlo.convert %150 : (tensor<102xf32>) -> tensor<102xf64>
    %152 = stablehlo.broadcast_in_dim %150, dims = [0] : (tensor<102xf32>) -> tensor<102x128xf32>
    %153 = stablehlo.broadcast_in_dim %137, dims = [1] : (tensor<128xf32>) -> tensor<102x128xf32>
    %154 = stablehlo.multiply %152, %153 : tensor<102x128xf32>
    %155 = stablehlo.convert %154 : (tensor<102x128xf32>) -> tensor<102x128xf64>
    %156 = stablehlo.multiply %7, %155 : tensor<102x128xf64>
    %157 = stablehlo.add %6, %156 : tensor<102x128xf64>
    %158 = stablehlo.multiply %arg18, %151 : tensor<102xf64>
    %159 = stablehlo.add %arg17, %158 : tensor<102xf64>
    %160 = stablehlo.dot_general %157, %124, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<102x128xf64>, tensor<128xf64>) -> tensor<102xf64>
    %161 = stablehlo.add %160, %159 : tensor<102xf64>
    %162 = stablehlo.reshape %161 : (tensor<102xf64>) -> tensor<1x2x51xf64>
    %163 = stablehlo.transpose %162, dims = [2, 1, 0] : (tensor<1x2x51xf64>) -> tensor<51x2x1xf64>
    %164 = stablehlo.reduce(%162 init: %cst_3) applies stablehlo.add across dimensions = [1] : (tensor<1x2x51xf64>, tensor<f64>) -> tensor<1x51xf64>
    %165 = stablehlo.reshape %164 : (tensor<1x51xf64>) -> tensor<51x1x1xf64>
    %166 = stablehlo.multiply %165, %cst_25 : tensor<51x1x1xf64>
    %167 = stablehlo.broadcast_in_dim %86, dims = [0] : (tensor<51xf64>) -> tensor<51x2x1xf64>
    %168 = stablehlo.add %167, %163 : tensor<51x2x1xf64>
    %169 = stablehlo.broadcast_in_dim %166, dims = [0, 1, 2] : (tensor<51x1x1xf64>) -> tensor<51x2x1xf64>
    %170 = stablehlo.subtract %168, %169 : tensor<51x2x1xf64>
    %171 = stablehlo.reduce(%170 init: %cst_2) applies stablehlo.maximum across dimensions = [0] : (tensor<51x2x1xf64>, tensor<f64>) -> tensor<2x1xf64>
    %172 = stablehlo.broadcast_in_dim %171, dims = [1, 2] : (tensor<2x1xf64>) -> tensor<51x2x1xf64>
    %173 = stablehlo.subtract %170, %172 : tensor<51x2x1xf64>
    %174 = stablehlo.exponential %173 : tensor<51x2x1xf64>
    %175 = stablehlo.transpose %174, dims = [2, 1, 0] : (tensor<51x2x1xf64>) -> tensor<1x2x51xf64>
    %176 = stablehlo.reduce(%174 init: %cst_3) applies stablehlo.add across dimensions = [0] : (tensor<51x2x1xf64>, tensor<f64>) -> tensor<2x1xf64>
    %177 = stablehlo.broadcast_in_dim %176, dims = [1, 0] : (tensor<2x1xf64>) -> tensor<1x2x51xf64>
    %178 = stablehlo.divide %175, %177 : tensor<1x2x51xf64>
    return %178 : tensor<1x2x51xf64>
  }
}