#include "ops/Softmax.h"
#include <stdexcept>
#include <cmath>

Tensor Softmax(const Tensor& input){
    if(input.getRank()!=1){
        throw std::invalid_argument("Softmax requires rank-1 tensor");
    }

    Tensor result(input.getShape());
    auto* inputData= input.getData();
    auto* resultData= result.getData();


    float maxvalue= inputData[0];

    for(size_t i=0;i<input.getSize();i++){
        if(inputData[i]>maxvalue){
            maxvalue=inputData[i];
        }
    }

    float sum=0.0f;

    for(size_t i=0;i<input.getSize();i++){
        resultData[i]=std::exp(inputData[i]-maxvalue);
        sum+=resultData[i];

    }

    for(size_t i=0;i<input.getSize();i++){
        resultData[i] /= sum;
    }

    return result;


}