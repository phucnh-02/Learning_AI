# Linear Algebra - Part 1: Matrices & Determinants

## Table of contents

0. [Terminology and notation](#0-terminology-and-notation)
1. [Matrices: definitions and special types](#1-matrices-definitions-and-special-types)
2. [Matrix operations](#2-matrix-operations)
3. [Determinants](#3-determinants)
4. [Rank of a matrix](#4-rank-of-a-matrix)
5. [Invertible matrices](#5-invertible-matrices)
6. [Big picture: equivalent conditions](#6-big-picture-equivalent-conditions)
7. [Cheat sheet and NumPy reference](#7-cheat-sheet-and-numpy-reference)

---

## 0. Terminology and notation

- **Scalar multiple:** bội số vô hướng, là kết quả nhận được khi nhân một vectơ (hoặc ma trận) với một số vô hướng (ví dụ như số thực $k$).
- **Binomial formula:** công thức nhị thức Newton.
- **minor:** ma trận / định thức con.
- **singular:** suy biến.
- **non-singular:** không suy biến, tức là định thức khác $0$.
- **Adjugate:** ma trận phụ hợp, là ma trận chuyển vị của ma trận phụ đại số (cofactor matrix).

## 1. Matrices: definitions and special types

### 1.1 Definition

An $m \times n$ **matrix** over $\mathbb{R}$ is a table of $m \times n$ numbers arranged in $m$ rows and $n$ columns:

```math
A = \begin{bmatrix}
a_{11} & a_{12} & \dots & a_{1n} \\
a_{21} & a_{22} & \dots & a_{2n} \\
\vdots & \vdots & \ddots & \vdots \\
a_{m1} & a_{m2} & \dots & a_{mn}
\end{bmatrix} = (a_{ij})_{m \times n}
```

- $`a_{ij}`$ is the entry in **row $i$, column $j$**.
- $`M_{m \times n}(\mathbb{R})`$ = set of all $m \times n$ real matrices.
- A **square matrix of order $n$** has $m = n$. The set is $`M_n(\mathbb{R})`$.
- The entries $`a_{ii}`$ form the **main diagonal**.

> **ML note:** a dataset is an $`n_{\text{samples}} \times n_{\text{features}}`$ matrix; a dense layer's weights are a matrix.

### 1.2 Special matrices

| Name | Definition | Example |
|---|---|---|
| **Zero matrix** $0$ | all entries are $0$ | $`\begin{bmatrix} 0 & 0 \\ 0 & 0 \end{bmatrix}`$ |
| **Diagonal** | square, $`a_{ij} = 0`$ for all $i \neq j$ (diagonal entries may be $0$ or not) | $\mathrm{diag}(1,4,-2)$ |
| **Identity** $`I_n`$ | diagonal with $`a_{ii} = 1`$ | $`\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}`$ |
| **Upper triangular** | square, $`a_{ij} = 0`$ for all $i > j$ | $`\begin{bmatrix} 1 & 2 & 3 \\ 0 & 2 & 4 \\ 0 & 0 & 8 \end{bmatrix}`$ |
| **Lower triangular** | square, $`a_{ij} = 0`$ for all $i < j$ | $`\begin{bmatrix} 1 & 0 & 0 \\ 1 & 2 & 0 \\ 2 & 3 & 8 \end{bmatrix}`$ |
| **Column matrix** | only one column ($m \times 1$) | $`\begin{bmatrix} a_1 \\ \vdots \\ a_m \end{bmatrix}`$ |
| **Row matrix** | only one row ($1 \times n$) | $`\begin{bmatrix} a_1 & \dots & a_n \end{bmatrix}`$ |
| **Symmetric** | $A = A^T$, i.e. $`a_{ij} = a_{ji}`$ | $`\begin{bmatrix} 1 & 2 & 5 \\ 2 & 7 & 4 \\ 5 & 4 & 0 \end{bmatrix}`$ |

Remark: every diagonal matrix is both upper and lower triangular.

### 1.3 Equality and transpose

- **Equality:** $`A = (a_{ij})_{m \times n}`$ and $`B = (b_{ij})_{m \times n}`$ are equal if they have the same size and $`a_{ij} = b_{ij}`$ for all $i, j$.
- **Transpose:** for $`A = (a_{ij})_{m \times n}`$, $`A^T = (b_{ij})_{n \times m}`$ with $`b_{ij} = a_{ji}`$ (rows become columns).

```math
A = \begin{bmatrix} 1 & 2 & 5 \\ -9 & 7 & 4 \end{bmatrix} \quad \Rightarrow \quad A^T = \begin{bmatrix} 1 & -9 \\ 2 & 7 \\ 5 & 4 \end{bmatrix}
```

---

## 2. Matrix operations

### 2.1 Addition and scalar multiplication

- **Sum** (same size only): $`A + B = (a_{ij} + b_{ij})_{m \times n}`$.
- **Scalar multiple:** $`cA = (ca_{ij})_{m \times n}`$. Also $-A = (-1)A$ and $A - B = A + (-1)B$.

**Properties** (for $`A, B, C \in M_{m \times n}`$, $a, b \in \mathbb{R}$):

| Addition | Scalar multiplication |
|---|---|
| $A + B = B + A$ | $(a + b)A = aA + bA$ |
| $(A + B) + C = A + (B + C)$ | $a(A + B) = aA + aB$ |
| $0 + A = A = A + 0$ | $1 \cdot A = A$, $0 \cdot A = 0$, $a \cdot 0 = 0$ |
| | $a(bA) = (ab)A$ |

### 2.2 Matrix multiplication

For $`A = (a_{ij})_{m \times n}`$ and $`B = (b_{jk})_{n \times p}`$, the product $`AB = (c_{ik})_{m \times p}`$ is

```math
c_{ik} = a_{i1}b_{1k} + a_{i2}b_{2k} + \dots + a_{in}b_{nk} = \sum_{j=1}^{n} a_{ij}b_{jk}.
```

- **Condition:** #columns of $A$ = #rows of $B$. Size rule: $(m \times n)(n \times p) = (m \times p)$.
- Entry $`c_{ik}`$ = (row $i$ of $A$) $\cdot$ (column $k$ of $B$).

**Properties** (whenever the operations are defined):

1. $(AB)C = A(BC)$ - associative
2. $IA = A = AI$
3. $A(B + C) = AB + AC$ and $(A + B)C = AC + BC$ - distributive
4. $a(AB) = (aA)B = A(aB)$

> **Multiplication is NOT commutative:** in general $AB \neq BA$ (one of them may not even exist).
> Consequences: $(A + B)^2 = A^2 + AB + BA + B^2 \neq A^2 + 2AB + B^2$ in general; the binomial formula only holds if $AB = BA$.

### 2.3 Matrix powers and matrix polynomials

- For square $A$: $`A^k = \underbrace{A \cdot A \cdots A}_{k \text{ times}}`$, with convention $A^0 = I$.
- For $`P(x) = a_k x^k + \dots + a_1 x + a_0`$ and square $A$, define $`P(A) = a_k A^k + \dots + a_1 A + a_0 I`$. (Note the constant term becomes $`a_0 I`$.)

**Proof technique - induction on the power** (example): for $`A = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}`$ compute $A^2, A^3, \dots$, guess $`A^n = 2^{n-1}A`$, then prove: base $n = 1$ is trivial; if $`A^k = 2^{k-1}A`$ then $`A^{k+1} = A^k A = 2^{k-1}A^2 = 2^{k-1} \cdot 2A = 2^k A`$.

### 2.4 Transpose rules

For $A, B$ of size $m \times n$, $C$ of size $n \times p$, $\alpha \in \mathbb{R}$:

1. $(A + B)^T = A^T + B^T$
2. $(AC)^T = C^T A^T$ - **order reverses**
3. $(A^T)^T = A$
4. $(\alpha A)^T = \alpha A^T$

---

## 3. Determinants

The determinant is defined only for **square** matrices; notation $\det(A)$ or $\lvert A \rvert$.

### 3.1 Small cases

- Order 1: $\det[a] = a$.
- Order 2:

```math
\begin{vmatrix} a & b \\ c & d \end{vmatrix} = ad - bc
```

- Order 3 (Sarrus rule):

```math
\begin{vmatrix}
a_{11} & a_{12} & a_{13} \\
a_{21} & a_{22} & a_{23} \\
a_{31} & a_{32} & a_{33}
\end{vmatrix}
= a_{11}a_{22}a_{33} + a_{13}a_{21}a_{32} + a_{12}a_{23}a_{31} - a_{31}a_{22}a_{13} - a_{11}a_{23}a_{32} - a_{33}a_{12}a_{21}
```

### 3.2 Cofactors and Laplace expansion (order $n$)

- $`M_{ik}`$ = the $(n - 1) \times (n - 1)$ matrix obtained from $A$ by **deleting row $i$ and column $k$**.
- **Cofactor** (algebraic complement) of $`a_{ik}`$: $`A_{ik} = (-1)^{i+k} \det(M_{ik})`$.

**Expansion along row $i$** (for each fixed $i$, $1 \le i \le n$):

```math
\det(A) = a_{i1}A_{i1} + a_{i2}A_{i2} + \dots + a_{in}A_{in} = \sum_{k=1}^{n} a_{ik}A_{ik}.
```

**Expansion along column $j$** (for each fixed $j$, $1 \le j \le n$; gives the same value):

```math
\det(A) = a_{1j}A_{1j} + a_{2j}A_{2j} + \dots + a_{nj}A_{nj} = \sum_{k=1}^{n} a_{kj}A_{kj}.
```

Sign pattern $(-1)^{i+k}$ (checkerboard):

```math
\begin{bmatrix}
+ & - & + & - \\
- & + & - & + \\
+ & - & + & - \\
- & + & - & +
\end{bmatrix}
```

**Tip:** expand along the row/column with the most zeros.

### 3.3 Triangular matrices

If $A$ is upper (or lower) triangular, then $`\det(A) = a_{11}a_{22}\cdots a_{nn}`$ (product of the diagonal).
Example:

```math
\det\begin{bmatrix}
2 & 4 & 1 & 2 \\
0 & 1 & 5 & -1 \\
0 & 0 & -3 & 1 \\
0 & 0 & 0 & 6
\end{bmatrix} = 2 \cdot 1 \cdot (-3) \cdot 6 = -36.
```

### 3.4 Properties

*Every property stated for rows also holds for columns.*

1. For any square matrix $A$, the determinant is invariant under transposition: $\det(A^T) = \det(A)$, also written $\lvert A^T \rvert = \lvert A \rvert$.
2. Let $A$ be a square matrix. If any of the following conditions holds:
   1. $A$ has a zero row (or column);
   2. $A$ has two identical rows (or columns);
   3. one row (or column) of $A$ is a scalar multiple of another row (or column);

   then $\det(A) = 0$.
3. Let $A$ and $B$ be square matrices of the same order.
   1. If $B$ is obtained from $A$ by interchanging two rows (or columns), then $\det(B) = -\det(A)$.
   2. If $B$ is obtained from $A$ by multiplying a row (or column) by a scalar $c$, then $\det(B) = c\det(A)$.
4. Let $A$ be an $n \times n$ matrix and $c \in \mathbb{R}$. Then $\det(cA) = c^n \det(A)$.
5. The determinant remains unchanged if a scalar multiple of one row (or column) is added to another row (or column).
6. Let $A$ and $B$ be $n \times n$ matrices. Then $\det(AB) = \det(A)\det(B)$.

**Effect of elementary row/column operations on the determinant**

| Operation | Notation | Effect |
|---|---|---|
| Swap rows $i, j$ | $`h_i \leftrightarrow h_j`$ | $\det \mapsto -\det$ |
| Multiply row $i$ by $c$ | $`h_i \to ch_i`$ | $\det \mapsto c\det$ |
| Add $c \cdot$ (row $i$) to row $j$ | $`h_j \to h_j + ch_i`$ | $\det$ unchanged |

### 3.5 How to compute a determinant

1. **Gaussian elimination to triangular form** (most efficient for large matrices): use the three operations above (track sign flips and scalings), then multiply the diagonal.
2. **Laplace expansion** after creating many zeros in one row/column.
3. **Special structure** - see the advanced examples below.

**Verification of property 6:** for $`A = \begin{bmatrix} 4 & 3 \\ 2 & 1 \end{bmatrix}`$, $`B = \begin{bmatrix} 1 & 1 \\ 3 & 2 \end{bmatrix}`$: $`AB = \begin{bmatrix} 13 & 10 \\ 5 & 4 \end{bmatrix}`$, $\det(AB) = 2 = (-2)(-1) = \det A \det B$.

### 3.6 Advanced techniques

**Matrix $`D_n = \det(I + ab^T)`$** with entries $`d_{ij} = \delta_{ij} + a_i b_j`$:

```math
D_n = \begin{vmatrix}
1 + a_1 b_1 & a_1 b_2 & \cdots & a_1 b_n \\
a_2 b_1 & 1 + a_2 b_2 & \cdots & a_2 b_n \\
\vdots & \vdots & \ddots & \vdots \\
a_n b_1 & a_n b_2 & \cdots & 1 + a_n b_n
\end{vmatrix} = 1 + a_1 b_1 + a_2 b_2 + \dots + a_n b_n .
```

- *Method 1 - recurrence:* split the last column as a sum of two columns, giving $`D_n = D_{n-1} + a_n b_n`$; unroll down to $`D_1 = 1 + a_1 b_1`$.
- *Method 2 - split into a sum:* write each column as (type-1 column) + (type-2 column), expand into $2^n$ determinants. Those with $\ge 2$ type-2 columns vanish (proportional columns); those with exactly one type-2 column (column $i$) give $`a_i b_i`$; the one with none gives $1$.

**Matrix $`A = (\sin(a_i + a_j))_{n \times n}`$ - write as a product.** Since $`\sin(a_i + a_j) = \sin a_i \cos a_j + \cos a_i \sin a_j`$, $A = ST$ where $S$ has rows $`(\sin a_i, \cos a_i, 0, \dots, 0)`$ and $T$ has first two rows $`(\cos a_j)_j`$ and $`(\sin a_j)_j`$, rest zero. Using $\det(AB) = \det A \det B$:

```math
\det A = \begin{cases}
0, & n \ge 3 \\
-\sin^2(a_1 - a_2), & n = 2 \\
\sin 2a_1, & n = 1
\end{cases}
```

---

## 4. Rank of a matrix

### 4.1 Minors

- A **sub-matrix of order $k$** of $A$ ($m \times n$) is formed by the entries at the intersection of any $k$ rows and $k$ columns.
- Its determinant is a **minor of order $k$**.
- Example: in

```math
A = \begin{bmatrix}
1 & 1 & 2 & 3 & -4 \\
0 & 2 & 3 & 0 & 1 \\
0 & 0 & 3 & 0 & 1 \\
0 & 0 & 0 & 0 & 0
\end{bmatrix}
```

rows $\{1, 2\}$ and columns $\{2, 4\}$ give $`\begin{bmatrix} 1 & 3 \\ 2 & 0 \end{bmatrix}`$.

### 4.2 Definition (via minors)

For $A \neq 0$, $\mathrm{rank}(A) = r(A)$ is the **largest order of a non-zero minor** of $A$. Convention: $r(0) = 0$.

Equivalently: $r(A) = k$ if $A$ has a non-zero minor of order $k$ **and** all minors of order $> k$ are $0$. (Clearly $r(A) \le \min(m, n)$.)

### 4.3 Bordering-minor method

1. Find a minor $`D_1 \neq 0`$ of order $s$.
2. Examine **all** minors of order $s + 1$ that **contain** $`D_1`$:
   - if all are $0$ (or none exist) $\Rightarrow$ $r(A) = s$;
   - if some $`D_2 \neq 0`$ of order $s + 1$ exists, repeat with minors of order $s + 2$ containing $`D_2`$.
3. Stop when you reach a non-zero minor $D$ of order $r$ whose bordering minors of order $r + 1$ are all $0$ (or absent). Then $r(A) = r$.

### 4.4 Basic facts

- Square $A$ of order $n$:
  - $\det(A) \neq 0 \iff r(A) = n$;
  - $\det(A) = 0 \iff r(A) < n$.
- $r(A) = r(A^T)$.

### 4.5 Echelon form (row-echelon)

A non-zero matrix is in **echelon form** if
1. all non-zero rows are **above** any all-zero rows, and
2. for two consecutive non-zero rows, the first non-zero entry of the lower row is **strictly to the right** of the first non-zero entry of the upper row.

Echelon:

```math
\begin{bmatrix} 1 & 2 \\ 0 & 2 \end{bmatrix}, \quad
\begin{bmatrix} 3 & 2 & 3 \\ 0 & 1 & 3 \\ 0 & 0 & 0 \end{bmatrix}, \quad
\begin{bmatrix} 1 & 2 & 3 & 4 \\ 0 & 0 & 1 & 2 \\ 0 & 0 & 0 & 3 \end{bmatrix}
```

Not echelon:

```math
\begin{bmatrix} 0 & 0 \\ 1 & 2 \end{bmatrix} \text{ (zero row on top)}, \quad
\begin{bmatrix} 0 & 1 & 2 \\ 1 & 2 & 3 \end{bmatrix} \text{ (pivot not to the right)}, \quad
\begin{bmatrix} 1 & 2 & 3 \\ 2 & 1 & 3 \end{bmatrix}
```

### 4.6 Elementary operations and the rank algorithm

**Elementary operations** (on rows; the same on columns):

1. swap two rows: $`h_i \leftrightarrow h_j`$
2. multiply a row by $a \neq 0$: $`h_i \to ah_i`$
3. add a multiple of a row to another: $`h_i \to h_i + ah_j`$

**Theorem.**
1. Elementary operations **do not change the rank**.
2. Every non-zero matrix can be brought to echelon form by elementary operations.
3. For an echelon matrix, **rank = number of non-zero rows**.

**Algorithm:** reduce $A$ to an echelon matrix $B$ by elementary operations; then $r(A) = r(B) =$ #non-zero rows of $B$.

> Compare with determinants: row ops *change* $\det$ (by sign/scale) but never change *whether* it is zero, and never change the rank.

> **ML note:** rank = number of linearly independent rows/columns = "true dimensionality" of the data; low-rank structure underlies PCA, SVD and LoRA.

---

## 5. Invertible matrices

### 5.1 Definition

A square matrix $A$ of order $n$ is **invertible** (non-singular) if there is a square matrix $B$ of order $n$ with

```math
AB = BA = I.
```

Then $B = A^{-1}$ is the **inverse** of $A$. A square matrix that is not invertible is **singular**.

Example:

```math
\begin{bmatrix} 1 & 3 \\ 2 & 5 \end{bmatrix}^{-1} = \begin{bmatrix} -5 & 3 \\ 2 & -1 \end{bmatrix}.
```


### 5.2 Existence and uniqueness

- The inverse, if it exists, is **unique**.
- $A$ is invertible $\iff \det(A) \neq 0$ (equivalently $r(A) = n$).
- $\det(A^{-1}) = \dfrac{1}{\det(A)}$.

### 5.3 Properties (for invertible $A, B$)

1. $(A^{-1})^{-1} = A$
2. $(AB)^{-1} = B^{-1}A^{-1}$ - **order reverses**
3. $(A^T)^{-1} = (A^{-1})^T$
4. $(A^k)^{-1} = (A^{-1})^k$, $k \in \mathbb{N}$
5. $(cA)^{-1} = \dfrac{1}{c} A^{-1}$ for $c \neq 0$

### 5.4 Method 1 - Gauss–Jordan elimination

1. Form the augmented matrix $[A \mid I]$, where $I$ is the identity matrix of the same order as $A$.
2. Use **row operations only** to transform it into $[I \mid B]$.
3. Then $B = A^{-1}$.

If at some step the **left block gets a zero row**, $A$ is **not invertible**.

#### 5.4.1 Examples

**Example 1 (invertible).** Let

```math
A = \begin{bmatrix} 1 & 2 & 3 \\ 0 & 1 & 1 \\ 0 & 2 & 1 \end{bmatrix}.
```

*Step 1.* Form the augmented matrix $[A \mid I]$:

<!-- ```math
\left[\begin{array}{ccc|ccc}
1 & 2 & 3 & 1 & 0 & 0 \\
0 & 1 & 1 & 0 & 1 & 0 \\
0 & 2 & 1 & 0 & 0 & 1
\end{array}\right]
``` -->

```math
\left[\begin{matrix}
1 & 2 & 3 \\
0 & 1 & 1 \\
0 & 2 & 1 
\end{matrix}
\;\middle\vert\;
\begin{matrix}
1 & 0 & 0 \\
0 & 1 & 0 \\
0 & 0 & 1
\end{matrix}\right]
```

*Step 2.* After $`h_3 \to h_3 - 2h_2`$:

<!-- ```math
\left[\begin{array}{ccc|ccc}
1 & 2 & 3 & 1 & 0 & 0 \\
0 & 1 & 1 & 0 & 1 & 0 \\
0 & 0 & -1 & 0 & -2 & 1
\end{array}\right]
``` -->

```math
\left[\begin{matrix}
1 & 2 & 3 \\
0 & 1 & 1 \\
0 & 0 & -1 
\end{matrix}
\;\middle\vert\;
\begin{matrix}
1 & 0 & 0 \\
0 & 1 & 0 \\
0 & -2 & 1
\end{matrix}\right]
```

*Step 3.* After $`h_1 \to h_1 + 3h_3`$ and $`h_2 \to h_2 + h_3`$:

<!-- ```math
\left[\begin{array}{ccc|ccc}
1 & 2 & 0 & 1 & -6 & 3 \\
0 & 1 & 0 & 0 & -1 & 1 \\
0 & 0 & -1 & 0 & -2 & 1
\end{array}\right]
``` -->

```math
\left[\begin{matrix}
1 & 2 & 0 \\
0 & 1 & 0 \\
0 & 0 & -1 
\end{matrix}
\;\middle\vert\;
\begin{matrix}
1 & -6 & 3 \\
0 & -1 & 1 \\
0 & -2 & 1
\end{matrix}\right]
```

*Step 4.* After $`h_1 \to h_1 - 2h_2`$ and $`h_3 \to -h_3`$ the left block is $I$, i.e. $[I \mid A^{-1}]$:

<!-- ```math
\left[\begin{array}{ccc|ccc}
1 & 0 & 0 & 1 & -4 & 1 \\
0 & 1 & 0 & 0 & -1 & 1 \\
0 & 0 & 1 & 0 & 2 & -1
\end{array}\right]
``` -->

```math
\left[\begin{matrix}
1 & 0 & 0 \\
0 & 1 & 0 \\
0 & 0 & 1 
\end{matrix}
\;\middle\vert\;
\begin{matrix}
1 & -4 & 1 \\
0 & -1 & 1 \\
0 & 2 & -1
\end{matrix}\right]
```

*Conclusion:*

```math
A^{-1} = \begin{bmatrix} 1 & -4 & 1 \\ 0 & -1 & 1 \\ 0 & 2 & -1 \end{bmatrix}.
```

---

**Example 2 (singular).** Let

```math
A = \begin{bmatrix} 1 & -1 & 2 \\ 3 & -3 & 1 \\ 2 & -2 & -1 \end{bmatrix}.
```

*Step 1.* Form the augmented matrix $[A \mid I]$:

<!-- ```math
\left[\begin{array}{ccc|ccc}
1 & -1 & 2 & 1 & 0 & 0 \\
3 & -3 & 1 & 0 & 1 & 0 \\
2 & -2 & -1 & 0 & 0 & 1
\end{array}\right]
``` -->

```math
\left[\begin{matrix}
1 & -1 & 2 \\
3 & -3 & 1 \\
2 & -2 & -1 
\end{matrix}
\;\middle\vert\;
\begin{matrix}
1 & 0 & 0 \\
0 & 1 & 0 \\
0 & 0 & 1
\end{matrix}\right]
```

*Step 2.* After $`h_2 \to h_2 - 3h_1`$ and $`h_3 \to h_3 - 2h_1`$:

<!-- ```math
\left[\begin{array}{ccc|ccc}
1 & -1 & 2 & 1 & 0 & 0 \\
0 & 0 & -5 & -3 & 1 & 0 \\
0 & 0 & -5 & -2 & 0 & 1
\end{array}\right]
``` -->

```math
\left[\begin{matrix}
1 & -1 & 2 \\
0 & 0 & -5 \\
0 & 0 & -5 
\end{matrix}
\;\middle\vert\;
\begin{matrix}
1 & 0 & 0 \\
-3 & 1 & 0 \\
-2 & 0 & 1
\end{matrix}\right]
```

*Step 3.* After $`h_3 \to h_3 - h_2`$:

<!-- ```math
\left[\begin{array}{ccc|ccc}
1 & -1 & 2 & 1 & 0 & 0 \\
0 & 0 & -5 & -3 & 1 & 0 \\
0 & 0 & 0 & 1 & -1 & 1
\end{array}\right]
``` -->

```math
\left[\begin{matrix}
1 & -1 & 2 \\
0 & 0 & -5 \\
0 & 0 & 0 
\end{matrix}
\;\middle\vert\;
\begin{matrix}
1 & 0 & 0 \\
-3 & 1 & 0 \\
1 & -1 & 1
\end{matrix}\right]
```

*Conclusion:* the left block has a zero row, so $A^{-1}$ does not exist (columns 1 and 2 are proportional (tỷ lệ với nhau), so $\det A = 0$).

### 5.5 Method 2 - adjugate (adjoint) formula

1. **Prove that $A$ is invertible:** Compute the determinant and verify that $\det(A) \neq 0$.
2. **Determine the cofactors:** For each entry $`a_{ij}`$ of matrix $A$, find its corresponding cofactor $`A_{ij} = (-1)^{i+j} M_{ij}`$.
3. **Form the adjugate matrix and compute the inverse:** Let $`C = [A_{ij}]`$ be the cofactor matrix. Then, the adjugate matrix $\mathrm{adj}(A)$ is the transpose of $C$:

```math
\mathrm{adj}(A) = C^T = \begin{bmatrix}
A_{11} & A_{21} & \cdots & A_{n1} \\
A_{12} & A_{22} & \cdots & A_{n2} \\
\vdots & \vdots & \ddots & \vdots \\
A_{1n} & A_{2n} & \cdots & A_{nn}
\end{bmatrix}
```

For an invertible matrix $A$ ($\det(A) \neq 0$), the inverse matrix $A^{-1}$ is given by:

```math
A^{-1} = \frac{1}{\det(A)}\mathrm{adj}(A),
```

```math
\det(A^{-1}) = \frac{1}{\det(A)}.
```

Hence, $A\mathrm{adj}(A) = \det(A)I$, or equivalently, $\mathrm{adj}(A) = \det(A)A^{-1}$.

**Shortcut for $2 \times 2$:**

```math
\begin{bmatrix} a & b \\ c & d \end{bmatrix}^{-1} = \frac{1}{ad - bc} \begin{bmatrix} d & -b \\ -c & a \end{bmatrix}.
```

(Swap the diagonal, negate the off-diagonal, divide by the determinant.)

---

Example, given the matrix:

```math
A = \begin{bmatrix}
2 & 0 & 1 \\
-1 & 1 & 2 \\
4 & 1 & 3
\end{bmatrix}
```

1. **Prove that $A$ is invertible:** Compute the determinant of $A$.

```math
\det(A) = 2(1 \cdot 3 - 2 \cdot 1) - 0 + 1(-1 \cdot 1 - 1 \cdot 4) = 2(1) - 5 = -3 \neq 0
```

Since $\det(A) = -3 \neq 0$, the matrix $A$ is invertible.

2. **Determine the cofactors:** Calculate $`A_{ij} = (-1)^{i+j} M_{ij}`$ for each entry.

```math
\begin{aligned}
A_{11} &= +\begin{vmatrix} 1 & 2 \\ 1 & 3 \end{vmatrix} = 1, &
A_{12} &= -\begin{vmatrix} -1 & 2 \\ 4 & 3 \end{vmatrix} = 11, &
A_{13} &= +\begin{vmatrix} -1 & 1 \\ 4 & 1 \end{vmatrix} = -5 \\
A_{21} &= -\begin{vmatrix} 0 & 1 \\ 1 & 3 \end{vmatrix} = 1, &
A_{22} &= +\begin{vmatrix} 2 & 1 \\ 4 & 3 \end{vmatrix} = 2, &
A_{23} &= -\begin{vmatrix} 2 & 0 \\ 4 & 1 \end{vmatrix} = -2 \\
A_{31} &= +\begin{vmatrix} 0 & 1 \\ 1 & 2 \end{vmatrix} = -1, &
A_{32} &= -\begin{vmatrix} 2 & 1 \\ -1 & 2 \end{vmatrix} = -5, &
A_{33} &= +\begin{vmatrix} 2 & 0 \\ -1 & 1 \end{vmatrix} = 2
\end{aligned}
```

3. **Form the adjugate matrix and compute the inverse:** Let $`C = [A_{ij}]`$ be the cofactor matrix.

```math
C = \begin{bmatrix}
1 & 11 & -5 \\
1 & 2 & -2 \\
-1 & -5 & 2
\end{bmatrix}
```

The adjugate matrix $\mathrm{adj}(A)$ is the transpose of $C$:

```math
\mathrm{adj}(A) = C^T = \begin{bmatrix}
1 & 1 & -1 \\
11 & 2 & -5 \\
-5 & -2 & 2
\end{bmatrix}
```

Finally, the inverse matrix $A^{-1}$ is given by:

```math
A^{-1} = \frac{1}{\det(A)}\mathrm{adj}(A) = -\frac{1}{3} \begin{bmatrix}
1 & 1 & -1 \\
11 & 2 & -5 \\
-5 & -2 & 2
\end{bmatrix} = \begin{bmatrix}
-\frac{1}{3} & -\frac{1}{3} & \frac{1}{3} \\
-\frac{11}{3} & -\frac{2}{3} & \frac{5}{3} \\
\frac{5}{3} & \frac{2}{3} & -\frac{2}{3}
\end{bmatrix}
```

### 5.6 Solving matrix equations

For invertible $A, B$:

| Equation | Solution |
|---|---|
| $AX = C$ | $X = A^{-1}C$ |
| $XA = C$ | $X = CA^{-1}$ |
| $AXB = C$ | $X = A^{-1}CB^{-1}$ |
| $AX + kC = D$ | $X = A^{-1}(D - kC)$ |

> **Note:** Multiply on the **correct side** - matrices don't commute.

Example:

```math
X\begin{bmatrix} 1 & -6 \\ 2 & -10 \end{bmatrix} = \begin{bmatrix} 1 & -1 \\ 0 & 1 \end{bmatrix}
```

has the form $XA = C$, so $X = CA^{-1}$ with $\det(A) = -10 + 12 = 2$, giving:

```math
X = \begin{bmatrix} -4 & 5/2 \\ -1 & 1/2 \end{bmatrix}.
```

---

## 6. Big picture: equivalent conditions

For a **square** matrix $A$ of order $n$, the following are equivalent:

- $A$ is invertible (non-singular)
- $\det(A) \neq 0$
- $r(A) = n$ (full rank)
- $A$ can be row-reduced to $`I_n`$ (Gauss–Jordan succeeds, no zero row appears)
- $A^T$ is invertible as well (since $\det A^T = \det A$, $r(A^T) = r(A)$)

| Concept | Row op: swap | Row op: scale by $c$ | Row op: add multiple | Related invariants |
|---|---|---|---|---|
| $\det$ | $\times(-1)$ | $\times c$ | unchanged | $\det(AB) = \det A \det B$, $\det A^T = \det A$ |
| rank | unchanged | unchanged | unchanged | $r(A) = r(A^T)$ |

---

## 7. Cheat sheet and NumPy reference

| Theory | NumPy |
|---|---|
| $A + B$, $cA$ | `A + B`, `c * A` |
| Product $AB$ | `A @ B` (not `A * B`, which is element-wise) |
| Transpose $A^T$ | `A.T` |
| Power $A^k$ | `np.linalg.matrix_power(A, k)` |
| $\det A$ | `np.linalg.det(A)` |
| $r(A)$ | `np.linalg.matrix_rank(A)` |
| $A^{-1}$ | `np.linalg.inv(A)` |
| Solve $AX = C$ | `np.linalg.solve(A, C)` (preferred over `inv(A) @ C`) |
| Identity $`I_n`$ | `np.eye(n)` |

```python
import numpy as np

A = np.array([[3, 1, 2], [-2, 1, -1], [0, 2, 1]], dtype=float)
print(np.linalg.det(A))          # 2.9999999999999996
print(np.linalg.matrix_rank(A))  # 3
print(np.linalg.inv(A))          
# [[ 1.          1.         -1.        ]
#  [ 0.66666667  1.         -0.33333333]
#  [-1.33333333 -2.          1.66666667]]
```

**Remember**

- $AB \neq BA$; $(AB)^T = B^T A^T$; $(AB)^{-1} = B^{-1} A^{-1}$.
- $\det(AB) = \det A \det B$; $\det(cA) = c^n \det A$; $\det A^T = \det A$.
- Row ops: swap $\to$ sign flip; scale $\to$ scales $\det$; add multiple $\to$ no change.
- Invertible $\iff \det \neq 0 \iff$ full rank.
- Rank = number of non-zero rows of an echelon form.