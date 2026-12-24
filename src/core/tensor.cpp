#include "core/tensor.h"

#include <iostream>
#include <stdexcept>
#include <limits>
#include <cmath>
#include <algorithm>

using namespace std;


Tensor::Tensor(const std::vector<int>&shape){
    if(shape.empty()){
        throw invalid_argument("Tensor shape is empty");
    }
    this->shape=shape;
    strides.resize(shape.size());
    size_t totalelement=1;
    for(int i=static_cast<int>(shape.size())-1;i>=0;i--){
        if(shape[i]<=0){
            throw invalid_argument("Invalid tensor dimension");
        }
        strides[i]=totalelement;

        if(totalelement>data.max_size()/static_cast<size_t>(shape[i])){
            throw overflow_error("Tensor size overflow");
        }
        totalelement*=shape[i];
    }

    data.resize(totalelement,0.0f);
}



const std::vector<int>& Tensor::getShape() const {
    return shape;
}
int Tensor::getRank() const{
    return static_cast<int>(shape.size());
}

size_t Tensor::getSize() const{
    return data.size();
}

size_t Tensor::getOffset(const vector<int>& indices) const{
    if(indices.size()!=shape.size()){
        throw invalid_argument("Incorrect number of indices");
    }

    size_t offset=0;

    for(size_t i=0;i<indices.size();i++){
        if(indices[i]<0 || indices[i]>=shape[i]){
            throw out_of_range("Tensor index out of bound");
        }

        offset+=indices[i]*strides[i];
    }

    return offset;
}

float& Tensor::operator()(const vector<int>& indices){
    return data.at(getOffset(indices));
}

const float& Tensor::operator()(const vector<int>&indices) const{
   return data.at(getOffset(indices));

}

Tensor Tensor::operator+(const Tensor&other) const{
    if(shape !=other.shape){
        throw invalid_argument("Tensor shapes must match for addition ");
    }
    Tensor result(shape);
    for(int i=0;i<data.size();i++){
        result.data[i]=data[i]+other.data[i];
    }

    return result;
}
Tensor Tensor::operator-(const Tensor&other) const{
    if(shape!=other.shape){
        throw invalid_argument("Tensor shapes must match for subtraction");
    }

    Tensor result(shape);
    for(size_t i=0;i<data.size();i++){
        result.data[i]=data[i]-other.data[i];
    }
    return result;
}

Tensor Tensor::operator*(float scalar) const{
    Tensor result(shape);

    for(size_t i=0;i<data.size();i++){
        result.data[i]= data[i]*scalar;
    }

    return result;
}

Tensor Tensor::hadamard(const Tensor& other ) const{
    if(shape != other.shape){
        throw invalid_argument("Tensor shapes must match for hadamard multiplication");
    }
    Tensor result(shape);
    for(size_t i=0;i<data.size();i++){
        result.data[i]=data[i]*other.data[i];
    }
    return result;
}

Tensor Tensor::matmul(const Tensor& other) const{
    if(getRank() !=2 || other.getRank() !=2){
        throw invalid_argument("Matrix multiplication requires rank-2 tensors");
    }

    int rowsA=shape[0];
    int colsA =shape[1];

    int rowsB=other.shape[0];
    int colsB= other.shape[1];

    if(colsA!=rowsB){
        throw invalid_argument("Incompatible tensor dimensions for matrix multiplication");
    }
    Tensor result({rowsA,colsB});
    for(int i=0;i<rowsA;i++){
        for(int j=0;j<colsB;j++){
            float sum=0.0f;

            for(int k=0;k<colsA;k++){
                sum+=(*this)({i,k})*other({k,j});
            }

            result({i,j})=sum;
        }
    }
    return result;
}

Tensor Tensor::transpose() const{
    if(getRank() !=2){
        throw invalid_argument("Transpose currently requires a rank-2 tensor");
    }

    int rows=shape[0];
    int cols=shape[1];
    Tensor result({cols,rows});
    for(int i=0;i<rows;i++){
        for(int j=0;j<cols;j++){
            result({j,i})=(*this)({i,j});
        }
    }
    return result;
}

bool Tensor::operator==(const Tensor & other) const{
   if(shape!=other.shape){
    return false;
   }
   for(size_t i=0;i<data.size();i++){
    if(data[i]!=other.data[i]){
        return false;
    }
   }

   return true;
}

bool Tensor::operator!=(const Tensor& other) const{
    return !((*this)==other);
}

void Tensor::fill(float value) {
    for(float& element:data){
        element=value;
    }
}


float* Tensor::getData(){
    return data.data();
} 

const float* Tensor::getData() const{
    return data.data();
}

const vector<size_t>& Tensor::getStrides() const{
    return strides;
}

//checks whether the two float numbers are almost equal or not 
bool Tensor::allClose(const Tensor& reference, float rtol, float atol) const{
    if(shape!= reference.shape){
        return false;
    }

    if(!std::isfinite(rtol)||!std::isfinite(atol) || rtol<0 || atol<0 ){
        throw invalid_argument("Invalid Tolerence");
    }

    for(size_t i=0;i<data.size();i++){
        double a=data[i];
        double b= reference.data[i];
        if(!std::isfinite(a) || !std::isfinite(b)){
            return false;
        }

        if(std::fabs(a-b)>atol+rtol*std::fabs(b)){
            return false;
        }
    }

    return true;
}

void Tensor::print() const{
    if(getRank()==1){
        for(int i=0;i<shape[0];i++){
            cout<<data[i]<<" ";
        }
        cout<<endl;
    }
    else if(getRank()==2){
        int rows=shape[0];
        int cols=shape[1];
        for(int i=0;i<rows;i++){
            for(int j=0;j<cols;j++){
                cout<<(*this)({i,j})<<" ";
            }
            cout<<endl;
        }
    }else{
        cout<<"Printing currently supprots onl rank 1 and rank2 ";
    }
}


template <typename Operation>
Tensor Tensor::broadcastBinary(const Tensor& other, Operation op) const{
    int rankA= getRank();
    int rankB = other.getRank();
    int rank=max(rankA,rankB);

    vector<int> outShape(rank);
    vector<size_t>stridesA(rank,0);
    vector<size_t>stridesB(rank,0);


    for(int i=0;i<rank;i++){
        int idxA=i-(rank-rankA);
        int idxB=i-(rank-rankB);

        int dimA=(idxA>=0) ? shape[idxA]:1;
        int dimB= (idxB>=0)? other.shape[idxB]:1;

        if(dimA!=dimB && dimA!=1 && dimB!=1){
            throw invalid_argument("Incompatible shape for broadcasting");
        }

        outShape[i]=max(dimA,dimB);

        if(idxA>=0 && dimA!=1){
            stridesA[i]=strides[idxA];
        }

        if(idxB>=0 && dimB!=1){
            stridesB[i]=other.strides[idxB];
        }
    }

    Tensor result(outShape);
    for(size_t i=0;i<result.data.size();i++){
        size_t offsetA=0;
        size_t offsetB=0;
        size_t remaining =i;
        for(int d=0;d<rank;d++){
            size_t index = remaining/result.strides[d];
            remaining %=result.strides[d];

            offsetA += index *stridesA[d];
            offsetB += index*stridesB[d];

        }

        result.data[i]= op(data[offsetA], other.data[offsetB]);
    }
    return result;
}

