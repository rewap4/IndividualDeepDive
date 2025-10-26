package org.example

import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import kotlin.math.abs
import kotlin.math.sqrt

class ReadCsvToMatrixTest {

    @Test
    fun readCsvToMatrix() {
        // header + 3 rows; select columns 1 and 3 (0-based)
        val lines = listOf(
            "id,a,b,c",
            "1,10,100,1000",
            "2,20,200,2000",
            "3,30,300,3000"
        )

        val X = readCsvToMatrix(lines, hasHeader = true, featureIdx = intArrayOf(1, 3))

        assertEquals(3, X.size)
        assertArrayEquals(doubleArrayOf(10.0, 1000.0), X[0], 1e-9)
        assertArrayEquals(doubleArrayOf(20.0, 2000.0), X[1], 1e-9)
        assertArrayEquals(doubleArrayOf(30.0, 3000.0), X[2], 1e-9)
    }

    @Test
    fun zscore() {
        // simple 3x2 matrix
        val X = arrayOf(
            doubleArrayOf(1.0, 10.0),
            doubleArrayOf(2.0, 20.0),
            doubleArrayOf(3.0, 30.0)
        )
        val Z = zscore(X)

        // means equivalent to 0
        val mean0 = (Z[0][0] + Z[1][0] + Z[2][0]) / 3.0
        val mean1 = (Z[0][1] + Z[1][1] + Z[2][1]) / 3.0
        assertTrue(abs(mean0) < 1e-9)
        assertTrue(abs(mean1) < 1e-9)

        // sample std ~ 1
        fun sampleStd(col: Int): Double {
            val m = (Z[0][col] + Z[1][col] + Z[2][col]) / 3.0
            val v = (
                    (Z[0][col] - m) * (Z[0][col] - m) +
                            (Z[1][col] - m) * (Z[1][col] - m) +
                            (Z[2][col] - m) * (Z[2][col] - m)
                    ) / 2.0
            return sqrt(v)
        }
        assertEquals(1.0, sampleStd(0), 1e-9)
        assertEquals(1.0, sampleStd(1), 1e-9)
    }
}