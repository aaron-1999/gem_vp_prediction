from typing import Callable
import paddle

def Wagner25(A: paddle.Tensor,
             B: paddle.Tensor,
             C: paddle.Tensor,
             D: paddle.Tensor,
             E: paddle.Tensor,
             T: paddle.Tensor) -> paddle.Tensor:
    """
    Paddle implementation of Wagner-25 equation (Chemprop_VP style).

    Inputs:
      A..E: [B, 1] or [B]  (float32)
      T:    [B, 1] or [B]  (float32), expected to be reduced temperature Tr in (0,1]
    Output:
      lnP:  [B, 1]
    """
    # Make them 1D for elementwise ops
    A = paddle.reshape(A, [-1])
    B = paddle.reshape(B, [-1])
    C = paddle.reshape(C, [-1])
    D = paddle.reshape(D, [-1])
    E = paddle.reshape(E, [-1])
    T = paddle.reshape(T, [-1])

    tau = 1.0 - T
    # tau^1.5 and tau^2.5 work with paddle.pow
    lnP = A + paddle.divide(
        (B * tau +
         C * paddle.pow(tau, 1.5) +
         D * paddle.pow(tau, 2.5) +
         E * paddle.pow(tau, 5.0)),
        T
    )
    
    return paddle.unsqueeze(lnP, axis=1)  # [B,1]



def get_equation(eqn_name: str) -> Callable:
    """
    Get the empirical equation embedded in the model.
    """
    if eqn_name == "Wagner25":
        return Wagner25
    else:
        raise ValueError(f'Equation "{eqn_name}" is not supported.')