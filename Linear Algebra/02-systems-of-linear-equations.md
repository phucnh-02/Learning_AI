# Linear Algebra - Part 2: Systems of Linear Equations

> Study notes for the *Linear Algebra* (continues from [Part 1: Matrices & Determinants](01-matrices-determinants.md)).

## Table of contents

1. [Basic notions](#1-basic-notions)
2. [Cramer systems](#2-cramer-systems)
3. [Gaussian elimination](#3-gaussian-elimination)
4. [Homogeneous systems](#4-homogeneous-systems)
5. [Summary of results](#5-summary-of-results)
6. [Worked examples (with answers)](#6-worked-examples-with-answers)
7. [Cheat sheet and code reference](#7-cheat-sheet-and-code-reference)

**Prerequisites from Part 1:** matrix rank $r(A)$, elementary row operations, echelon form, determinants and invertibility. Throughout, all scalars are real numbers.

---

## 1. Basic notions

### 1.1 Linear equations and systems

**Definition 2.1.1 (Linear equation).** A *linear equation* in $n$ unknowns $`x_1,\dots,x_n`$ is an equation of the form

```math
a_1x_1 + a_2x_2 + \dots + a_nx_n = b,
```

where $`a_1,\dots,a_n,b\in\mathbb{R}`$.

> *Remark.* The coefficients may be arbitrary real constants (e.g. $\sqrt{2}$, $\sin\frac{\pi}{5}$, $`\log_8 3`$, $\pi^4$); what matters is that each unknown appears **only to the first power and is only multiplied by a constant**. Equations containing, for instance, $x^2$, $`\sqrt{x_1}`$, $`2/x_1`$, $`\cos x_2`$ or products such as $`x_1x_2`$ are **not** linear.

**Definition 2.1.3 (System of linear equations).** A *system of $m$ linear equations in $n$ unknowns* is a collection of $m$ linear equations in $n$ unknowns:

```math
\begin{cases}
a_{11}x_1 + a_{12}x_2 + \dots + a_{1n}x_n = b_1 \\
a_{21}x_1 + a_{22}x_2 + \dots + a_{2n}x_n = b_2 \\
\qquad\vdots \\
a_{m1}x_1 + a_{m2}x_2 + \dots + a_{mn}x_n = b_m
\end{cases} \qquad (1)
```

The numbers $`a_{ij}`$ are the *coefficients* of $`x_j`$, and $`b_i`$ are the *constant terms* (free coefficients).

**Definition 2.1.5 (Solution).** An $n$-tuple $`(c_1,\dots,c_n)\in\mathbb{R}^n`$ is a *solution* of (1) if substituting $`x_1=c_1,\dots,x_n=c_n`$ turns every equation of (1) into an identity. To *solve* a system is to determine **all** of its solutions (its solution set).

*Example 2.1.6.* $(-3,8,3)$ is a solution of

```math
\begin{cases}
x_1 + x_2 - x_3 = 2 \\
x_2 - 3x_3 = -1 \\
x_2 - 2x_3 = 2
\end{cases}
```

since $-3+8-3=2$, $8-9=-1$, $8-6=2$.

**Definition 2.1.7 (Equivalent systems).** Two systems of linear equations in the same number of unknowns are *equivalent* if they have the same solution set.

*Example 2.1.8.* The two systems

```math
\begin{cases}
x_1 + x_2 = 2 \\
x_2 = -1
\end{cases}
\qquad\text{and}\qquad
\begin{cases}
x_1 + 2x_2 = 1 \\
2x_1 + 3x_2 = 3
\end{cases}
```

are equivalent: both have solution set $`\{(3,-1)\}`$.

### 1.2 Matrix formulation

**Definition 2.1.9.** For system (1) define

```math
A = \begin{bmatrix} 
a_{11} & \cdots & a_{1n} \\ 
\vdots & \ddots & \vdots \\ 
a_{m1} & \cdots & a_{mn} 
\end{bmatrix} \quad (\text{coefficient matrix}),

```

```math
% \overline{A} = 
% \left[\begin{array}{ccc|c} 
% a_{11} & \cdots & a_{1n} & b_1 \\ 
% \vdots & \ddots & \vdots & \vdots \\ 
% a_{m1} & \cdots & a_{mn} & b_m 
% \end{array}\right] \quad (\text{augmented matrix}),

\overline{A} = \left[
\begin{matrix} 
a_{11} & \cdots & a_{1n} \\ 
\vdots & \ddots & \vdots \\ 
a_{m1} & \cdots & a_{mn} 
\end{matrix}
\;\middle\vert\;
\begin{matrix} 
b_1 \\ \vdots \\ b_m 
\end{matrix}\right] \quad (\text{augmented matrix}),
```

```math
X = \begin{bmatrix} x_1 \\ \vdots \\ x_n \end{bmatrix} \ (\text{matrix of unknowns}), \qquad B = \begin{bmatrix} b_1 \\ \vdots \\ b_m \end{bmatrix} \ (\text{matrix of constant terms}).
```

System (1) is then equivalent to the single **matrix equation**

```math
AX = B,
```

called the *matrix form* of (1). The augmented matrix is also written $`[A\mid B]`$.

*Example 2.1.10.* The system

```math
\begin{cases}
x_1 + x_2 + x_3 = 1 \\
2x_1 + 3x_2 + 4x_3 = 2 \\
4x_1 + 2x_2 = 3
\end{cases}
```

has augmented matrix and matrix form

```math
% \overline{A} = 
% \left[\begin{array}{ccc|c} 
% 1 & 1 & 1 & 1 \\ 
% 2 & 3 & 4 & 2 \\ 
% 4 & 2 & 0 & 3 
% \end{array}\right],

\overline{A} = \left[
\begin{matrix} 
1 & 1 & 1 \\ 
2 & 3 & 4 \\ 
4 & 2 & 0
\end{matrix}
\;\middle\vert\;
\begin{matrix} 
1 \\ 2 \\ 3 
\end{matrix}\right] \quad (\text{augmented matrix}),
\quad
\begin{bmatrix} 1 & 1 & 1 \\ 2 & 3 & 4 \\ 4 & 2 & 0 \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix}
=
\begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix} \quad (\text{matrix form}).
```

> **ML note:** $AX=B$ is the central object of linear models: in linear regression $`X_{\text{data}}\,w\approx y`$, where the rows of the data matrix are the equations and the weights $w$ are the unknowns.

---

## 2. Cramer systems

**Definition 2.2.1 (Cramer system).** A *Cramer system* is a linear system $AX=B$ in which $A$ is a **square matrix with $\det(A)\neq 0$**.

*Example 2.2.2.* The system

```math
\begin{cases}
x_1 + 2x_2 = 1 \\
2x_1 + 3x_2 = 3
\end{cases}
```

is a Cramer system because

```math
\det\begin{bmatrix} 1 & 2 \\ 2 & 3 \end{bmatrix} = -1 \neq 0.
```

**Theorem 2.2.3 (Cramer's rule).** A Cramer system $AX=B$ has **exactly one solution**, given by

```math
x_j = \frac{\det(A_j)}{\det(A)}, \qquad j = 1,\dots,n,
```

where $`A_j`$ is the matrix obtained from $A$ by **replacing its $j$-th column with the column $B$**.

*Proof (added).* Since $\det(A)\neq 0$, $A$ is invertible ([Part 1 - §5.2](01-matrices-determinants.md#52-existence-and-uniqueness)), so $AX=B\iff X=A^{-1}B$; hence the solution exists and is unique. By the adjugate formula ([Part 1 - §5.5](01-matrices-determinants.md#55-method-2---adjugate-adjoint-formula)), $A^{-1}=\frac{1}{\det(A)}\mathrm{adj}(A)$, so

```math
x_j = \frac{1}{\det(A)} \sum_{k=1}^{n} A_{kj}\,b_k,
```

where $`A_{kj}`$ is the cofactor of $`a_{kj}`$. The sum $`\sum_k b_k A_{kj}`$ is exactly the Laplace expansion of $`\det(A_j)`$ along its $j$-th column (the cofactors of that column do not depend on the column itself). $\blacksquare$

*Example 2.2.4.* Solve

```math
\begin{cases}
x_1 + x_2 - x_3 = 2 \\
5x_1 + 8x_2 + 2x_3 = 3 \\
2x_1 + 3x_2 + x_3 = -1
\end{cases}
```

We compute the determinants:

```math
\lvert A \rvert = \begin{vmatrix} 1 & 1 & -1 \\ 5 & 8 & 2 \\ 2 & 3 & 1 \end{vmatrix} = 2, \qquad
\lvert A_1 \rvert = \begin{vmatrix} 2 & 1 & -1 \\ 3 & 8 & 2 \\ -1 & 3 & 1 \end{vmatrix} = -18,
```

```math
\lvert A_2 \rvert = \begin{vmatrix} 1 & 2 & -1 \\ 5 & 3 & 2 \\ 2 & -1 & 1 \end{vmatrix} = 14, \qquad
\lvert A_3 \rvert = \begin{vmatrix} 1 & 1 & 2 \\ 5 & 8 & 3 \\ 2 & 3 & -1 \end{vmatrix} = -8.
```

Hence $`x_1=\frac{\det(A_1)}{\det(A)}=-9,\ x_2=\frac{\det(A_2)}{\det(A)}=7,\ x_3=\frac{\det(A_3)}{\det(A)}=-4`$; the solution set is $`\{(-9,7,-4)\}`$.

> **Remark (added).** Cramer's rule applies only to *square, non-singular* systems, and is of mostly theoretical value: computing $n+1$ determinants is far more expensive than Gaussian elimination (§3). It is useful for $[2\times 2]$ or $[3\times 3]$ systems and for symbolic dependence of the solution on parameters.

---

## 3. Gaussian elimination

### 3.1 Row operations preserve the solution set

**Theorem 2.3.1.** The following operations transform a system of linear equations into an **equivalent** system:

1. interchanging two equations;
2. multiplying one equation by a **non-zero** scalar $a$;
3. adding to one equation a scalar multiple of another equation.

These correspond exactly to the elementary row operations on the augmented matrix $\overline{A}$ ([Part 1 - §4.6](01-matrices-determinants.md#46-elementary-operations-and-the-rank-algorithm)). Consequently, to solve a linear system one applies elementary row operations to $\overline{A}$ until it reaches echelon form; this procedure is called **Gaussian elimination**.

*Proof sketch (added).* Each operation is invertible by an operation of the same type (swap again; multiply by $a^{-1}$; subtract the multiple). Hence every solution of the old system solves the new one and conversely. $\blacksquare$

### 3.2 Solvability: the Kronecker–Capelli (Rouché–Capelli) theorem

**Theorem 2.3.2.** Let $AX=B$ be a system of $m$ equations in $n$ unknowns, with coefficient matrix $A$ and augmented matrix $\overline{A}$. Then:

1. if $`r(A)<r(\overline{A})`$, the system has **no solution** (inconsistent);
2. if $r(A)=r(\overline{A})=n$, the system has **exactly one solution**;
3. if $`r(A)=r(\overline{A})=k<n`$, the system has **infinitely many solutions**, depending on $n-k$ free parameters.

> *Remarks.*
> - Always $r(A)\le r(\overline{A})\le r(A)+1$ **(added)**, since $\overline{A}$ has one extra column; so (1)–(3) exhaust all cases.
> - $`r(A)<r(\overline{A})`$ means that, in the echelon form of $\overline{A}$, some row has the shape $`[\,0\ \cdots\ 0\mid c\,]`$ with $c\neq 0$, i.e. the contradictory equation $0=c$.

### 3.3 Pivots and reduced echelon form

**Definition 2.3.3.** The first non-zero entry of a row (counting from the left) is called the **pivot** (leading entry, "phần tử cơ sở") of that row. A **reduced echelon matrix** is an echelon matrix in which **every pivot equals $1$**. Example:

```math
\begin{bmatrix} 1 & 2 & 3 & 4 \\ 0 & 1 & 0 & 2 \\ 0 & 0 & 0 & 1 \end{bmatrix}, 
\quad
\begin{bmatrix} 1 & 2 & 3 & 4 \\ 0 & 0 & 1 & 2 \\ 0 & 0 & 0 & 0 \end{bmatrix}.
```

> **Terminology.** In these slides "reduced echelon" only requires pivots $=1$. In many textbooks, the *reduced row echelon form* (RREF, Gauss–Jordan) additionally requires zeros **above** each pivot. The algorithm below works with either; RREF just makes back-substitution trivial.

### 3.4 Algorithm (Gaussian elimination)

To solve $AX=B$:

1. Write the augmented matrix $\overline{A}$.
2. Use elementary **row** operations to bring $\overline{A}$ to (reduced) echelon form.
3. Read off the equivalent system (Theorem 2.3.1). If a row $`[\,0\cdots 0\mid c\,]`$, $c\neq 0$, occurs, the system is inconsistent; stop.
4. Otherwise solve by **back-substitution**, from the last non-zero equation upward.
5. If infinitely many solutions exist, assign **free parameters** to the unknowns whose columns **contain no pivot** (free variables), and express the pivot variables (basic variables) in terms of them.

Number of free parameters $= n - r(A)$.

### 3.5 Discussion of systems with a parameter

When coefficients depend on a parameter $m$, reduce $\overline{A}$ keeping $m$ symbolic (never divide by an expression that might be $0$ without treating that case separately), then apply Theorem 2.3.2 for each value (or range) of $m$. See Examples 2.3.8 and 2.3.9 below.

---

## 4. Homogeneous systems

**Definition 2.4.1.** A linear system is *homogeneous* if it has the form $AX=0$, i.e. all constant terms are $0$.

**Trivial solution.** The $n$-tuple $(0,0,\dots,0)$ is always a solution of $AX=0$; it is called the **trivial solution**. Therefore a homogeneous system is never inconsistent.

**Remark 2.4.3.** For a homogeneous system $AX=0$ with $n$ unknowns:

1. $r(A)=r(\overline{A})$ (the extra column of $\overline{A}$ is zero, so it does not change the rank);
2. if $r(A)=n$, the system has a **unique** solution, the trivial one;
3. if $`r(A)=k<n`$, the system has **infinitely many** solutions depending on $n-k$ parameters $`t_1,\dots,t_{n-k}`$.

**Definition (Fundamental system of solutions).** In case 3, assign the parameters successively

```math
(t_1,\dots,t_{n-k}) = (1,0,\dots,0),\ (0,1,\dots,0),\ \dots,\ (0,0,\dots,1)
```

to obtain solutions $`X_1,X_2,\dots,X_{n-k}`$. The family $`\{X_1,\dots,X_{n-k}\}`$ is called a **fundamental system of solutions** of $AX=0$.

**Proposition (added).** Every solution of $AX=0$ can be written as $`X=t_1X_1+\dots+t_{n-k}X_{n-k}`$ with $`t_i\in\mathbb{R}`$. (The parametrisation of the basic variables is linear and homogeneous in the parameters.)

**Corollaries (added).**

- If $`m<n`$ (fewer equations than unknowns), then $`r(A)\le m<n`$, so $AX=0$ has non-trivial solutions.
- For a square system ($m=n$): $AX=0$ has a non-trivial solution $\iff\det(A)=0$.
- If $`X_p`$ is any particular solution of $AX=B$, then the general solution is $`X_p+X_h`$, where $`X_h`$ ranges over the solutions of $AX=0$.

> **Preview of Chapter 3 (added):** the solution set of $AX=0$ is a **vector subspace** of $\mathbb{R}^n$ (the *null space* of $A$) of dimension $n-r(A)$, and a fundamental system of solutions is a **basis** of it. This is the *rank–nullity* theorem for matrices.

---

## 5. Summary of results

**Decision table for $AX=B$ ($m$ equations, $n$ unknowns)**

| Condition | Number of solutions | Parameters |
|---|---|---|
| $`r(A)<r(\overline{A})`$ | none | – |
| $r(A)=r(\overline{A})=n$ | exactly one | 0 |
| $`r(A)=r(\overline{A})=k<n`$ | infinitely many | $n-k$ |

**Special cases**

| System | Criterion | Result |
|---|---|---|
| Square, $\det(A)\neq 0$ (Cramer) | $r(A)=n$ | unique solution $`x_j=\det(A_j)/\det(A)`$, or $X=A^{-1}B$ |
| Homogeneous $AX=0$ | always consistent | trivial solution only if $r(A)=n$; else $n-r(A)$ parameters |
| Homogeneous, square | $\det(A)=0$ | non-trivial solutions exist |

**Procedure in practice:** write $\overline{A}$ → row-reduce → compare $r(A)$ and $r(\overline{A})$ → back-substitute with free parameters on the non-pivot columns.

---

## 6. Worked examples (with answers)

### Example 2.2.4 (Cramer's rule)

```math
\begin{cases}
x_1 + x_2 - x_3 = 2 \\
5x_1 + 8x_2 + 2x_3 = 3 \\
2x_1 + 3x_2 + x_3 = -1
\end{cases}
```

```math
\det(A) = \begin{vmatrix} 1 & 1 & -1 \\ 5 & 8 & 2 \\ 2 & 3 & 1 \end{vmatrix} = 2, \qquad
\det(A_1) = \begin{vmatrix} 2 & 1 & -1 \\ 3 & 8 & 2 \\ -1 & 3 & 1 \end{vmatrix} = -18
```

```math
\det(A_2) = \begin{vmatrix} 1 & 2 & -1 \\ 5 & 3 & 2 \\ 2 & -1 & 1 \end{vmatrix} = 14, \qquad
\det(A_3) = \begin{vmatrix} 1 & 1 & 2 \\ 5 & 8 & 3 \\ 2 & 3 & -1 \end{vmatrix} = -8
```

Hence $`x_1 = -9`$, $`x_2 = 7`$, $`x_3 = -4`$. Solution set: $`\{(-9, 7, -4)\}`$.

---

### Example 2.3.4 (infinitely many solutions)

```math
\begin{cases}
3x_1 - 6x_2 + 3x_4 = 12 \\
-2x_1 + 4x_2 + 2x_3 - x_4 = -11 \\
4x_1 - 8x_2 + 6x_3 + 7x_4 = 7
\end{cases}
```

Reduced echelon form of the augmented matrix:

```math
% \overline{A'} =
% \left[\begin{array}{cccc|c} 
% 1 & -2 & 0 & 1 & 4 \\ 
% 0 & 0 & 1 & \frac{1}{2} & -\frac{3}{2} \\ 
% 0 & 0 & 0 & 0 & 0 
% \end{array}\right]

\overline{A'} =
\left[
\begin{matrix}
1 & -2 & 0 & 1 \\
0 & 0 & 1 & \frac{1}{2} \\
0 & 0 & 0 & 0
\end{matrix}
\;\middle\vert\;
\begin{matrix}
4 \\
-\frac{3}{2} \\
0
\end{matrix}
\right]
```

Here $`r(A) = r(\overline{A}) = r(\overline{A'}) = 2 < 4`$, so the solutions depend on $4 - 2 = 2$ parameters. The pivots lie in columns 1 and 3, so the free variables are $`x_2 = a`$ and $`x_4 = b`$:

```math
\left\{ \left(4 + 2a - b,\; a,\; -\tfrac{3}{2} - \tfrac{b}{2},\; b\right) \mid a, b \in \mathbb{R} \right\}
```

---

### Example 2.3.5 (unique solution)

```math
\begin{cases}
x_1 + x_2 - x_3 = 2 \\
2x_1 + 3x_2 + x_3 = -1 \\
5x_1 + 8x_2 + 2x_3 = 3
\end{cases}
```

Elimination gives the equivalent triangular system

```math
\begin{cases} x_1 + x_2 - x_3 = 2 \\ x_2 + 3x_3 = -5 \\ x_3 = -4 \end{cases}
\iff
\begin{cases} x_1 = -9 \\ x_2 = 7 \\ x_3 = -4 \end{cases}
```

Solution set: $`\{(-9, 7, -4)\}`$. (This is Example 2.2.4 with the equations in a different order.)

---

### Example 2.3.6 (no solution)

```math
\begin{cases}
3x_1 + 7x_2 - 7x_3 + 11x_4 = 5 \\
2x_1 + 4x_2 - 6x_3 + 10x_4 = 3 \\
2x_1 + 5x_2 - 4x_3 + 6x_4 = 4
\end{cases}
```

*Step 1.* Form the augmented matrix $[A \mid B]$:

```math
% \overline{A} = 
% \left[\begin{array}{cccc|c}
% 3 & 7 & -7 & 11 & 5 \\
% 2 & 4 & -6 & 10 & 3 \\
% 2 & 5 & -4 & 6 & 4
% \end{array}\right]

\overline{A} = 
\left[
\begin{matrix}
3 & 7 & -7 & 11 \\
2 & 4 & -6 & 10 \\
2 & 5 & -4 & 6
\end{matrix}
\;\middle\vert\;
\begin{matrix}
5 \\
3 \\
4
\end{matrix}
\right]

```

*Step 2.* After $`h_1 \to h_1 - h_2`$:

```math
% \overline{A'} =
% \left[\begin{array}{cccc|c} 
% 1 & 3 & -1 & 1 & 2 \\
% 2 & 4 & -6 & 10 & 3 \\
% 2 & 5 & -4 & 6 & 4
% \end{array}\right]

\overline{A'} =
\left[
\begin{matrix}
1 & 3 & -1 & 1 \\
2 & 4 & -6 & 10 \\
2 & 5 & -4 & 6
\end{matrix}
\;\middle\vert\;
\begin{matrix}
2 \\
3 \\
4
\end{matrix}
\right]


```

*Step 3.* After $`h_2 \to h_2 - 2h_1`$ and $`h_3 \to h_3 - 2h_1`$:

```math
% \overline{A'} =
% \left[\begin{array}{cccc|c} 
% 1 & 3 & -1 & 1 & 2 \\
% 0 & -2 & -4 & 8 & -1 \\
% 0 & -1 & -2 & 4 & 0
% \end{array}\right]

\overline{A'} =
\left[
\begin{matrix}
1 & 3 & -1 & 1 \\
0 & -2 & -4 & 8 \\
0 & -1 & -2 & 4
\end{matrix}
\;\middle\vert\;
\begin{matrix}
2 \\
-1 \\
0
\end{matrix}
\right]

```

*Step 4.* After $`h_3 \to h_2 - \frac{1}{2}h_2`$:

```math
% \overline{A'} =
% \left[\begin{array}{cccc|c} 
% 1 & 3 & -1 & 1 & 2 \\
% 0 & -2 & -4 & 8 & -1 \\
% 0 & 0 & 0 & 0 & \frac{1}{2}
% \end{array}\right]

\overline{A'} =
\left[
\begin{matrix}
1 & 3 & -1 & 1 \\
0 & -2 & -4 & 8 \\
0 & 0 & 0 & 0\vphantom{\frac{1}{2}}
\end{matrix}
\;\middle\vert\;
\begin{matrix}
2 \\
-1 \\
\frac{1}{2}
\end{matrix}
\right]

```

The last row is $`[\,0\ 0\ 0\ 0 \mid \frac{1}{2}\,]`$, with $\frac{1}{2} \neq0$. Since $`r(A) = 2 < r(\overline{A}) = 3`$, the system has **no solution**.

---

### Example 2.3.8 (discussion by a parameter *m*)

```math
\begin{cases}
x_1 + 2x_2 - x_3 + 4x_4 = 2 \\
3x_1 + 3x_2 + 5x_4 = 3 \\
x_1 + 7x_2 - 4x_3 + 11x_4 = m \\
4x_1 + 8x_2 - 4x_3 + 16x_4 = m + 1
\end{cases}
```

*Step 1.* Form the augmented matrix $[A \mid B]$:

```math
% \overline{A} = 
% \left[\begin{array}{cccc|c}
% 1 & 2 & -1 & 4 & 2 \\
% 3 & 3 & 0 & 5 & 3 \\
% 1 & 7 & -4 & 11 & m \\
% 4 & 8 & -4 & 16 & m + 1
% \end{array}\right]

\overline{A} = 
\left[
\begin{matrix}
1 & 2 & -1 & 4 \\
3 & 3 & 0 & 5 \\
1 & 7 & -4 & 11 \\
4 & 8 & -4 & 16
\end{matrix}
\;\middle\vert\;
\begin{matrix}
2 \\
3 \\
m \\
m + 1
\end{matrix}
\right]

```

*Step 2.* After $`h_2 \to h_2 - 3h_1`$, $`h_3 \to h_3 - h_1`$ and $`h_4 \to h_4 - 4h_1`$:

```math
% \overline{A'} = 
% \left[\begin{array}{cccc|c}
% 1 & 2 & -1 & 4 & 2 \\
% 0 & -3 & 3 & -7 & -3 \\
% 0 & 5 & -3 & 7 & m - 2 \\
% 0 & 0 & 0 & 0 & m - 7
% \end{array}\right]

\overline{A'} = 
\left[
\begin{matrix}
1 & 2 & -1 & 4 \\
0 & -3 & 3 & -7 \\
0 & 5 & -3 & 7 \\
0 & 0 & 0 & 0
\end{matrix}
\;\middle\vert\;
\begin{matrix}
2 \\
-3 \\
m - 2 \\
m - 7
\end{matrix}
\right]

```

*Step 3.* After $`h_3 \to h_3 + h_2 - h_1`$ and $`h_2 \to -\frac{1}{3} h_2`$:

```math
% \overline{A'} = 
% \left[\begin{array}{cccc|c}
% 1 & 2 & -1 & 4 & 2 \\
% 0 & 1 & -1 & \frac{7}{3} & 1 \\
% 0 & 0 & 1 & -4 & m - 7 \\
% 0 & 0 & 0 & 0 & m - 7
% \end{array}\right]

\overline{A'} = 
\left[
\begin{matrix}
1 & 2 & -1 & 4 \\
0 & 1 & -1 & \frac{7}{3} \\
0 & 0 & 1 & -4 \\
0 & 0 & 0 & 0
\end{matrix}
\;\middle\vert\;
\begin{matrix}
2 \\
1\vphantom{\frac{7}{3}} \\
m - 7 \\
m - 7
\end{matrix}
\right]


```

Here $r(A) = r(A') = 3$ for every $m$. The $4 \times 4$ minor made of columns 1, 2, 3 and the constants column, so:
- If $m \neq 7$: $`r(A) < r(\overline{A}) = r(\overline{A'}) = 4`$, so the system has **no solution**.
- If $m = 7$: $`r(A) = r(\overline{A}) = r(\overline{A'}) = 3 < 4`$, so there is one free parameter. Setting $`x_4 = t`$:

```math
\left\{ \left(-\tfrac{10t}{3},\; \tfrac{5}{3}t+1,\; 4t,\; t\right) \mid t \in \mathbb{R} \right\}
```

---

### Example 2.3.9 (existence of solutions)

```math
\begin{cases}
x + 2y + m^2 z = 1 \\
x + 2y + 4z = 2 \\
x + 3y + 9z = 3
\end{cases}
```

*Step 1.* Form the augmented matrix $[A \mid B]$:

```math
% \overline{A} =
% \left[\begin{array}{ccc|c}
% 1 & 2 & m^2 & 1 \\
% 1 & 2 & 4 & 2 \\
% 1 & 3 & 9 & 3
% \end{array}\right]

\overline{A} =
\left[
\begin{matrix}
1 & 2 & m^2 \\
1 & 2 & 4 \\
1 & 3 & 9
\end{matrix}
\;\middle\vert\;
\begin{matrix}
1 \\
2 \\
3
\end{matrix}
\right]


```

*Step 2.* After $`h_2 \to h_2 - h_1`$ and $`h_3 \to h_3 - h_1`$:

```math
% \overline{A'} =
% \left[\begin{array}{ccc|c}
% 1 & 2 & m^2 & 1 \\
% 0 & 0 & 4 - m^2 & 1 \\
% 0 & 1 & 9 - m^2 & 2
% \end{array}\right]

\overline{A'} =
\left[
\begin{matrix}
1 & 2 & m^2 \\
0 & 0 & 4 - m^2 \\
0 & 1 & 9 - m^2
\end{matrix}
\;\middle\vert\;
\begin{matrix}
1 \\
1 \\
2
\end{matrix}
\right] 


```

*Step 3.* After $`h_2 \leftrightarrow h_3`$. Row reduction of the augmented matrix gives

```math
% \overline{A'} = \left[\begin{array}{ccc|c} 1 & 2 & m^2 & 1 \\ 0 & 1 & 9 - m^2 & 2 \\ 0 & 0 & 4 - m^2 & 1 \end{array}\right]

\overline{A'} =
\left[
\begin{matrix}
1 & 2 & m^2 \\
0 & 1 & 9 - m^2 \\
0 & 0 & 4 - m^2
\end{matrix}
\;\middle\vert\;
\begin{matrix}
1 \\
2 \\
1
\end{matrix}
\right] 


```

- If $m^2 = 4$: the last row is $0 = 1$ (no solution). 
- If $m^2 \neq 4$: $r(A) = r(\overline{A}) = r(\overline{A'}) \ge 3$ and the solution is unique.

Hence the system is solvable **if and only if $m \neq \pm 2$**.

---

### Example 2.4.2 (homogeneous)

```math
\begin{cases}
x_1 + 2x_2 + 3x_3 = 0 \\
x_1 + 3x_2 + 5x_3 = 0
\end{cases}
```

Here $`r(A) = 2 < 3`$, so there is one parameter. Set $`x_3 = t`$. Solution set: $`\{(t, -2t, t) \mid t \in \mathbb{R}\}`$.

---

### Example 2.4.4 (fundamental system of solutions)

```math
\begin{cases}
x_1 + 2x_2 - 3x_3 + 5x_4 = 0 \\
x_1 + 3x_2 - x_3 + x_4 = 0 \\
2x_1 + 5x_2 - 4x_3 + 6x_4 = 0
\end{cases}
```
*Step 1.* Form the augmented matrix $[A \mid B]$:

```math
% \overline{A} =
% \left[\begin{array}{cccc|c}
% 1 & 2 & -3 & 5 & 0 \\
% 1 & 3 & -1 & 1 & 0 \\
% 2 & 5 & -4 & 6 & 0
% \end{array}\right]

\overline{A} =
\left[
\begin{matrix}
1 & 2 & -3 & 5 \\
1 & 3 & -1 & 1 \\
2 & 5 & -4 & 6
\end{matrix}
\;\middle\vert\;
\begin{matrix}
0 \\
0 \\
0
\end{matrix}
\right]

```

*Step 2.* After $`h_2 \to h_2 - h_1`$ and $`h_3 \to h_3 - 2h_1`$:

```math
% \overline{A'} =
% \left[\begin{array}{cccc|c}
% 1 & 2 & -3 & 5 & 0 \\
% 0 & 1 & 2 & -4 & 0 \\
% 0 & 1 & 2 & -4 & 0
% \end{array}\right]

\overline{A'} =
\left[
\begin{matrix}
1 & 2 & -3 & 5 \\
0 & 1 & 2 & -4 \\
0 & 1 & 2 & -4
\end{matrix}
\;\middle\vert\;
\begin{matrix}
0 \\
0 \\
0
\end{matrix}
\right] 

```

*Step 3.* After $`h_3 \to h_3 - h_2`$ and $`h_1 \to h_1 - 2h_1`$:

```math
% \overline{A'} =
% \left[\begin{array}{cccc|c} 
% 1 & 0 & -7 & 13 & 0 \\ 
% 0 & 1 & 2 & -4 & 0 \\ 
% 0 & 0 & 0 & 0 & 0 
% \end{array}\right]

\overline{A'} =
\left[
\begin{matrix}
1 & 0 & -7 & 13 \\
0 & 1 & 2 & -4 \\
0 & 0 & 0 & 0
\end{matrix}
\;\middle\vert\;
\begin{matrix}
0 \\
0 \\
0
\end{matrix}
\right]

```

Reduced form of the coefficient matrix:

```math
A' =
\begin{bmatrix} 
1 & 0 & -7 & 13 \\ 
0 & 1 & 2 & -4 \\ 
0 & 0 & 0 & 0 
\end{bmatrix}

```

So $r(A) = r(A') = r(\overline{A}) = r(\overline{A'}) = 2 < 4$ and there are $4 - 2 = 2$ parameters. Set $`x_3 = a`$, $`x_4 = b`$; then $`x_2 = -2a + 4b`$ and $`x_1 = 7a - 13b`$:

```math
\left\{ (7a - 13b,\; -2a + 4b,\; a,\; b) \mid a, b \in \mathbb{R} \right\}
```

**Fundamental system of solutions** 
- There are 2 free parameters, let $(a, b) = (1, 0)$ and $(a, b) = (0, 1)$. So 2 equivalent/corresponding fundamental system of solutions are 

```math
X_1 = (7, -2, 1, 0), \qquad X_2 = (-13, 4, 0, 1)
```

---

## 7. Cheat sheet and code reference

| Task | Tool |
|---|---|
| Solve a square non-singular system | `np.linalg.solve(A, b)` |
| Least-squares solution of an over-determined system | `np.linalg.lstsq(A, b, rcond=None)` |
| Ranks $r(A)$, $r(\overline{A})$ | `np.linalg.matrix_rank(A)`, `np.linalg.matrix_rank(np.c_[A, b])` |
| Reduced Row Echelon Form (RREF), pivots | `sympy.Matrix(M).rref()` → `(rref_matrix, pivot_columns)` |
| Fundamental system of $AX=0$ (null-space basis) | `sympy.Matrix(A).nullspace()` or `scipy.linalg.null_space(A)` |

```python
import sympy as sp

# Example 2.4.4: homogeneous system
A = sp.Matrix([[1, 2, -3, 5], [1, 3, -1, 1], [2, 5, -4, 6]])
R, pivots = A.rref()
print("Reduced Row Echelon Form:", R)    # Matrix([[1, 0, -7, 13], [0, 1, 2, -4], [0, 0, 0, 0]])
print("Pivot columns: ", pivots)         # Pivot columns: (0, 1)  -> Basic variables: x1, x2; Free variables: x3, x4
print(A.nullspace())  
# [Matrix([
# [7], 
# [-2], 
# [1], 
# [0]
# ]), 
# Matrix([
# [-13], 
# [4], 
# [0], 
# [1]]
# )]

# Example 2.3.6: test solvability via ranks
M = sp.Matrix([[3, 7, -7, 11, 5], [2, 4, -6, 10, 3], [2, 5, -4, 6, 4]])
print(f"r(A) = {M[:, :4].rank()} < r(A_bar) = {M.rank()}: -> no solution")   # r(A) = 2 < r(A_bar) = 3 -> no solution
```

**Remember**

- $AX=B$ is solvable $\iff r(A)=r(\overline{A})$; the number of free parameters is $n-r(A)$.
- Free variables correspond to the **non-pivot** columns of $A$.
- Cramer's rule: only for square systems with $\det(A)\neq 0$; $`x_j=\det(A_j)/\det(A)`$.
- Homogeneous systems are always consistent; non-trivial solutions exist iff $`r(A)<n`$.
- General solution of $AX=B$ = particular solution + general solution of $AX=0$.