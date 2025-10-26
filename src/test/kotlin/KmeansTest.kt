package org.example

import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test

class KmeansTest {

    // tests a small 2-cluster with data (points near (0,0) and (5,5))
    private fun smallData(): Array<DoubleArray> = arrayOf(
        doubleArrayOf(0.0, 0.0), doubleArrayOf(0.2, 0.1), doubleArrayOf(0.1, 0.2), doubleArrayOf(0.3, 0.1),
        doubleArrayOf(5.0, 5.0), doubleArrayOf(5.1, 5.2), doubleArrayOf(4.9, 5.0), doubleArrayOf(5.2, 4.9)
    )

    @Test
    fun converges_and_sizes() {
        val X = smallData()
        val res = kmeans(X, k = 2, maxIter = 100, tol = 1e-6, init = "kpp", seed = 1)
        assertEquals(X.size, res.labels.size)
        assertTrue(res.iterations <= 100)
        assertTrue(res.sse >= 0.0)
    }

    @Test
    fun kmeanspp_vs_random_sse() {
        val X = smallData()
        val sseRandom = kmeans(X, 2, 100, 1e-6, "random", 7).sse
        val sseKpp    = kmeans(X, 2, 100, 1e-6, "kpp",    7).sse
        assertTrue(sseKpp <= sseRandom + 1e-6)
    }
}
