import sys
from perceptron.experiments.test_features import run_all_tests
from perceptron.experiments.benchmark import (
    performance_benchmark,
    optimizer_comparison,
    activation_comparison,
    benchmark_scalability
)
from perceptron.utils.logger import logger


def run_unit_tests():
    """Run comprehensive unit tests for all modules."""
    logger.info("="*80)
    logger.info("ADVANCED PERCEPTRON - COMPREHENSIVE TEST SUITE")
    logger.info("="*80)
    
    logger.info("\nPhase 1: Unit Tests")
    logger.info("="*80)
    test_results = run_all_tests()
    
    logger.info("\nPhase 2: Performance Benchmarks")
    logger.info("="*80)
    
    logger.info("\n2.1 Configuration Benchmark")
    logger.info("-"*80)
    performance_benchmark(epochs=50, verbose=True)
    
    logger.info("\n2.2 Optimizer Comparison")
    logger.info("-"*80)
    data = [[0, 0], [0, 1], [1, 0], [1, 1]]
    labels = [0, 0, 0, 1]
    optimizer_comparison(data, labels, epochs=50)
    
    logger.info("\n2.3 Activation Function Comparison")
    logger.info("-"*80)
    activation_comparison(data, labels, epochs=50)
    
    logger.info("\n2.4 Scalability Benchmark")
    logger.info("-"*80)
    benchmark_scalability(base_size=2, max_size=50, step=10)
    
    logger.info("\n" + "="*80)
    logger.info("TEST SUITE COMPLETE")
    logger.info("="*80)
    
    passed = sum(1 for r in test_results.values() if r == "PASS")
    total = len(test_results)
    
    logger.info(f"\nFinal Results: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("✓ All tests passed successfully!")
        return 0
    else:
        logger.error(f"✗ {total - passed} test(s) failed")
        return 1


if __name__ == "__main__":
    exit_code = run_unit_tests()
    sys.exit(exit_code)
