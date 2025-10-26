package org.example

import kotlin.io.path.Path
import kotlin.io.path.readLines
import kotlin.math.sqrt
import kotlin.system.measureNanoTime

data class Fit(
    val centers: Array<DoubleArray>,
    val labels: IntArray,
    val iterations: Int,
    val sse: Double
)

fun main() {
    val CSV_PATH = "Data/Customer Purchasing Behaviors.csv"
    val HAS_HEADER = true
    // variables used are user_id, age, annual_income, purchase_amount, loyalty_score, region, purchase_frequency
    val FEATURE_IDX = intArrayOf(3, 6, 4) // purchase_amount, purchase_frequency, loyalty_score
    val FEATURE_NAMES = arrayOf("purchase_amount", "purchase_frequency", "loyalty_score")
    val NORMALIZE_Z = true

    val KS = listOf(2, 3, 4, 5, 6)
    val REPEATS = 3
    val MAX_ITER = 300
    val TOL = 1e-6
    val SEED = 42L

    val PRINT_PROFILES = true
    val PROFILE_K = 4
    val PROFILE_INIT = "kpp"


    val lines = Path(CSV_PATH).readLines().filter { it.isNotBlank() }
    require(lines.isNotEmpty()) { "Empty file: $CSV_PATH" }
    val Xfull = readCsvToMatrix(lines, HAS_HEADER, FEATURE_IDX)
    val X = if (NORMALIZE_Z) zscore(Xfull) else Xfull

    val n = X.size
    val d = if (n > 0) X[0].size else 0
    println("# Loaded rows=$n, features=$d, normalize=$NORMALIZE_Z")
    println("# Using features: ${FEATURE_NAMES.joinToString()}")
    println("# Per-iteration: O(n*k*d) ~ O($n*k*$d); memory ~ O(n*d + k*d)")
    println("k,init,repeats,mean_ms,std_ms,mean_iters,mean_sse")

    for (k in KS) {
        for (init in listOf("random", "kpp")) {
            val times = DoubleArray(REPEATS)
            val iters = IntArray(REPEATS)
            val sses = DoubleArray(REPEATS)
            repeat(REPEATS) { r ->
                lateinit var fit: Fit
                val elapsed = measureNanoTime { fit = kmeans(X, k, MAX_ITER, TOL, init, seed = SEED + r) }
                times[r] = elapsed / 1e6
                iters[r] = fit.iterations
                sses[r] = fit.sse
            }
            var tMean = 0.0; for (v in times) tMean += v; tMean /= REPEATS
            var tVar = 0.0; for (v in times) { val dv = v - tMean; tVar += dv * dv }; val tStd = sqrt(tVar / REPEATS)
            var itMean = 0.0; for (v in iters) itMean += v; itMean /= REPEATS
            var sseMean = 0.0; for (v in sses) sseMean += v; sseMean /= REPEATS
            println("$k,$init,$REPEATS,${"%.3f".format(tMean)},${"%.3f".format(tStd)},${"%.2f".format(itMean)},${"%.4f".format(sseMean)}")
        }
    }

    if (PRINT_PROFILES) {
        val fit = kmeans(X, PROFILE_K, MAX_ITER, TOL, PROFILE_INIT, SEED)
        val centers = fit.centers
        val sizes = IntArray(PROFILE_K); for (c in fit.labels) sizes[c]++
        println("\n# Cluster profiles (means per feature; z-scored=$NORMALIZE_Z):")
        for (c in 0 until PROFILE_K) {
            val indicesDesc = (0 until d).sortedByDescending { j -> centers[c][j] }
            val top = indicesDesc.take(3).joinToString { j -> "${FEATURE_NAMES[j]}=${"%.2f".format(centers[c][j])}" }
            val indicesAsc = (0 until d).sortedBy { j -> centers[c][j] }
            val low = indicesAsc.take(3).joinToString { j -> "${FEATURE_NAMES[j]}=${"%.2f".format(centers[c][j])}" }
            println("Cluster $c size=${sizes[c]}  top[$top]  low[$low]")
        }
        println("TIP: high purchase_amount + high purchase_frequency + high loyalty_score ⇒ VIPs for loyalty promos.")
    }
}

//analysis: The K-Means algorithm groups customers with similar behavior (such as spend, visit frequency,loyalty)
// into customer segments like “VIPs” “value shoppers” or “at-risk” so that marketers can tailor their product
// promos, pricing, and retention offers to each cluster based on real data. K-Means++ improves the starting points,
// usually resulting in more stable and accurate segments faster, which means better campaign targeting results.