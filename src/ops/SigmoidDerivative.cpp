#include "ops/SigmoidDerivative.h"
#include "ops/Sigmoid.h"


Tensor SigmoidDerivative(const Tensor& input) {
    Tensor sigmoidOutput= Sigmoid(input);
    Tensor result(input.getShape());
    const float* sigmoidData= sigmoidOutput.getData();
    float* resultData= result.getData();

    for(size_t i=0;i<input.getSize();i++){
        resultData[i]=sigmoidData[i]*(1.0-sigmoidData[i]);
    }

    return result;

}