// Direct cuSPARSE CSR SpMV (y = A x, fp64, 64-bit indices) for compare_cusparse.py.
// Setup and analysis happen once in cusparse_open; cusparse_run only launches the product.
#include <cuda_runtime.h>
#include <cusparse.h>
#include <cstdint>

struct Spmv {
  cusparseHandle_t handle;
  cusparseSpMatDescr_t mat;
  cusparseDnVecDescr_t x, y;
  cusparseSpMVAlg_t alg;
  void *indptr, *indices, *data, *xd, *yd, *buffer;
  int64_t rows;
};

static void* upload(const void* host, size_t bytes) {
  void* p = nullptr;
  if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
  cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice);
  return p;
}

extern "C" Spmv* cusparse_open(int64_t rows, int64_t cols, int64_t nnz, const int64_t* indptr,
                               const int64_t* indices, const double* data, const double* x,
                               int merge) {
  Spmv* s = new Spmv();
  s->rows = rows;
  s->alg = merge ? CUSPARSE_SPMV_CSR_ALG2 : CUSPARSE_SPMV_CSR_ALG1;
  s->indptr = upload(indptr, (rows + 1) * sizeof(int64_t));
  s->indices = upload(indices, nnz * sizeof(int64_t));
  s->data = upload(data, nnz * sizeof(double));
  s->xd = upload(x, cols * sizeof(double));
  cudaMalloc(&s->yd, rows * sizeof(double));
  cusparseCreate(&s->handle);
  cusparseCreateCsr(&s->mat, rows, cols, nnz, s->indptr, s->indices, s->data, CUSPARSE_INDEX_64I,
                    CUSPARSE_INDEX_64I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);
  cusparseCreateDnVec(&s->x, cols, s->xd, CUDA_R_64F);
  cusparseCreateDnVec(&s->y, rows, s->yd, CUDA_R_64F);
  const double one = 1.0, zero = 0.0;
  size_t bytes = 0;
  if (cusparseSpMV_bufferSize(s->handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, s->mat, s->x,
                              &zero, s->y, CUDA_R_64F, s->alg, &bytes) != CUSPARSE_STATUS_SUCCESS)
    return nullptr;
  cudaMalloc(&s->buffer, bytes ? bytes : 8);
  if (cusparseSpMV_preprocess(s->handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, s->mat, s->x,
                              &zero, s->y, CUDA_R_64F, s->alg, s->buffer) != CUSPARSE_STATUS_SUCCESS)
    return nullptr;
  return s;
}

extern "C" int cusparse_run(Spmv* s) {
  const double one = 1.0, zero = 0.0;
  return cusparseSpMV(s->handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, s->mat, s->x, &zero, s->y,
                      CUDA_R_64F, s->alg, s->buffer);
}

extern "C" void cusparse_result(Spmv* s, double* y) {
  cudaDeviceSynchronize();
  cudaMemcpy(y, s->yd, s->rows * sizeof(double), cudaMemcpyDeviceToHost);
}

extern "C" void cusparse_close(Spmv* s) {
  cusparseDestroySpMat(s->mat);
  cusparseDestroyDnVec(s->x);
  cusparseDestroyDnVec(s->y);
  cusparseDestroy(s->handle);
  for (void* p : {s->indptr, s->indices, s->data, s->xd, s->yd, s->buffer}) cudaFree(p);
  delete s;
}
