#include "ops/TanDerivative.h"
#include "ops/Tanh.h"

Tensor TanhDerivative(const Tensor& input){
    Tensor tanhoutput= Tanh(input);
    Tensor result(input.getShape());

    const float* tanhData= tanhoutput.getData();
    float* resultData= result.getData();

    for(size_t i=0;i<input.getSize();i++){
        resultData[i] = 1.0-(tanhData[i]*tanhData[i]);
    }
    return result;
}