#!/usr/bin/env python3
"""
Test Runner for Agentic GraphRAG
Provides comprehensive testing with different configurations and coverage reporting
"""

import os
import sys
import subprocess
import argparse
import json
from pathlib import Path
from typing import List, Dict, Any

# Add the app directory to the Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "app"))

class TestRunner:
    def __init__(self):
        self.project_root = Path(__file__).parent.parent
        self.app_dir = self.project_root / "app"
        self.tests_dir = self.project_root / "tests"
        
    def run_command(self, command: List[str], cwd: Path = None) -> subprocess.CompletedProcess:
        """Run a command and return the result"""
        if cwd is None:
            cwd = self.project_root
            
        print(f"Running: {' '.join(command)}")
        result = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True
        )
        return result
    
    def check_dependencies(self) -> bool:
        """Check if all required dependencies are installed"""
        print("🔍 Checking dependencies...")
        
        required_packages = [
            "pytest", "pytest-asyncio", "pytest-cov", 
            "black", "flake8", "mypy", "safety", "bandit"
        ]
        
        missing_packages = []
        for package in required_packages:
            try:
                __import__(package.replace("-", "_"))
            except ImportError:
                missing_packages.append(package)
        
        if missing_packages:
            print(f"❌ Missing packages: {', '.join(missing_packages)}")
            print("Install with: pip install " + " ".join(missing_packages))
            return False
        
        print("✅ All dependencies are installed")
        return True
    
    def run_linting(self) -> Dict[str, Any]:
        """Run code linting and formatting checks"""
        print("\n🔍 Running linting checks...")
        
        results = {}
        
        # Black formatting check
        print("  - Checking code formatting with Black...")
        black_result = self.run_command(["black", "--check", "--diff", "app/", "tests/"])
        results["black"] = {
            "passed": black_result.returncode == 0,
            "output": black_result.stdout + black_result.stderr
        }
        
        # Flake8 linting
        print("  - Running Flake8 linting...")
        flake8_result = self.run_command([
            "flake8", "app/", "tests/", 
            "--max-line-length=100", 
            "--ignore=E203,W503"
        ])
        results["flake8"] = {
            "passed": flake8_result.returncode == 0,
            "output": flake8_result.stdout + flake8_result.stderr
        }
        
        # MyPy type checking
        print("  - Running MyPy type checking...")
        mypy_result = self.run_command([
            "mypy", "app/", 
            "--ignore-missing-imports",
            "--no-strict-optional"
        ])
        results["mypy"] = {
            "passed": mypy_result.returncode == 0,
            "output": mypy_result.stdout + mypy_result.stderr
        }
        
        return results
    
    def run_security_checks(self) -> Dict[str, Any]:
        """Run security checks"""
        print("\n🔒 Running security checks...")
        
        results = {}
        
        # Safety check for known vulnerabilities
        print("  - Checking for known vulnerabilities with Safety...")
        safety_result = self.run_command(["safety", "check", "--json"])
        results["safety"] = {
            "passed": safety_result.returncode == 0,
            "output": safety_result.stdout + safety_result.stderr
        }
        
        # Bandit security linting
        print("  - Running Bandit security linting...")
        bandit_result = self.run_command([
            "bandit", "-r", "app/", 
            "-f", "json", 
            "-ll"
        ])
        results["bandit"] = {
            "passed": bandit_result.returncode == 0,
            "output": bandit_result.stdout + bandit.stderr
        }
        
        return results
    
    def run_tests(self, test_pattern: str = None, coverage: bool = True, 
                  parallel: bool = False, verbose: bool = True) -> Dict[str, Any]:
        """Run the test suite"""
        print(f"\n🧪 Running tests...")
        
        # Build pytest command
        cmd = ["pytest"]
        
        if verbose:
            cmd.append("-v")
        
        if coverage:
            cmd.extend([
                "--cov=app",
                "--cov-report=html",
                "--cov-report=term-missing",
                "--cov-report=json"
            ])
        
        if parallel:
            cmd.extend(["-n", "auto"])
        
        if test_pattern:
            cmd.append(f"-k {test_pattern}")
        else:
            cmd.append("tests/")
        
        # Run tests
        test_result = self.run_command(cmd)
        
        return {
            "passed": test_result.returncode == 0,
            "output": test_result.stdout + test_result.stderr,
            "returncode": test_result.returncode
        }
    
    def run_integration_tests(self) -> Dict[str, Any]:
        """Run integration tests that require services"""
        print("\n🔗 Running integration tests...")
        
        # Check if services are running
        services_status = self.check_services()
        if not services_status["all_running"]:
            print("⚠️  Some services are not running. Skipping integration tests.")
            return {
                "passed": False,
                "output": "Services not available",
                "services_status": services_status
            }
        
        # Run integration tests
        integration_result = self.run_command([
            "pytest", "tests/test_services.py", "-v", "-k", "integration"
        ])
        
        return {
            "passed": integration_result.returncode == 0,
            "output": integration_result.stdout + integration_result.stderr,
            "services_status": services_status
        }
    
    def check_services(self) -> Dict[str, Any]:
        """Check if required services are running"""
        print("🔍 Checking service availability...")
        
        services = {
            "mongodb": "mongodb://localhost:27017",
            "neo4j": "http://localhost:7474",
            "redis": "redis://localhost:6379",
            "qdrant": "http://localhost:6333"
        }
        
        status = {}
        for service, url in services.items():
            try:
                if service == "mongodb":
                    # Check MongoDB
                    result = self.run_command([
                        "python", "-c", 
                        "import pymongo; pymongo.MongoClient('mongodb://localhost:27017').admin.command('ping')"
                    ])
                    status[service] = result.returncode == 0
                elif service == "neo4j":
                    # Check Neo4j
                    result = self.run_command(["curl", "-f", "http://localhost:7474"])
                    status[service] = result.returncode == 0
                elif service == "redis":
                    # Check Redis
                    result = self.run_command([
                        "python", "-c", 
                        "import redis; redis.Redis(host='localhost', port=6379).ping()"
                    ])
                    status[service] = result.returncode == 0
                elif service == "qdrant":
                    # Check Qdrant
                    result = self.run_command(["curl", "-f", "http://localhost:6333/health"])
                    status[service] = result.returncode == 0
            except Exception as e:
                status[service] = False
        
        status["all_running"] = all(status.values())
        return status
    
    def generate_report(self, results: Dict[str, Any]) -> str:
        """Generate a comprehensive test report"""
        report = []
        report.append("=" * 60)
        report.append("🧪 AGENTIC GRAPHRAG TEST REPORT")
        report.append("=" * 60)
        
        # Test results
        if "tests" in results:
            test_result = results["tests"]
            status = "✅ PASSED" if test_result["passed"] else "❌ FAILED"
            report.append(f"\n📊 Test Results: {status}")
            if not test_result["passed"]:
                report.append(f"Return code: {test_result['returncode']}")
        
        # Linting results
        if "linting" in results:
            report.append("\n🔍 Linting Results:")
            for tool, result in results["linting"].items():
                status = "✅ PASSED" if result["passed"] else "❌ FAILED"
                report.append(f"  - {tool.upper()}: {status}")
        
        # Security results
        if "security" in results:
            report.append("\n🔒 Security Results:")
            for tool, result in results["security"].items():
                status = "✅ PASSED" if result["passed"] else "❌ FAILED"
                report.append(f"  - {tool.upper()}: {status}")
        
        # Integration tests
        if "integration" in results:
            integration_result = results["integration"]
            status = "✅ PASSED" if integration_result["passed"] else "❌ FAILED"
            report.append(f"\n🔗 Integration Tests: {status}")
        
        # Services status
        if "services" in results:
            services = results["services"]
            report.append("\n🖥️  Services Status:")
            for service, running in services.items():
                if service != "all_running":
                    status = "✅ RUNNING" if running else "❌ NOT RUNNING"
                    report.append(f"  - {service.upper()}: {status}")
        
        report.append("\n" + "=" * 60)
        return "\n".join(report)
    
    def run_full_suite(self, args: argparse.Namespace) -> bool:
        """Run the complete test suite"""
        print("🚀 Starting comprehensive test suite...")
        
        results = {}
        overall_success = True
        
        # Check dependencies
        if not self.check_dependencies():
            print("❌ Dependency check failed")
            return False
        
        # Run linting
        if args.lint:
            results["linting"] = self.run_linting()
            linting_passed = all(r["passed"] for r in results["linting"].values())
            if not linting_passed:
                overall_success = False
        
        # Run security checks
        if args.security:
            results["security"] = self.run_security_checks()
            security_passed = all(r["passed"] for r in results["security"].values())
            if not security_passed:
                overall_success = False
        
        # Run tests
        if args.tests:
            results["tests"] = self.run_tests(
                test_pattern=args.pattern,
                coverage=args.coverage,
                parallel=args.parallel,
                verbose=args.verbose
            )
            if not results["tests"]["passed"]:
                overall_success = False
        
        # Run integration tests
        if args.integration:
            results["integration"] = self.run_integration_tests()
            if not results["integration"]["passed"]:
                overall_success = False
        
        # Check services
        results["services"] = self.check_services()
        
        # Generate and display report
        report = self.generate_report(results)
        print(report)
        
        # Save report to file
        if args.report:
            report_file = self.project_root / "test_report.txt"
            with open(report_file, "w") as f:
                f.write(report)
            print(f"\n📄 Report saved to: {report_file}")
        
        return overall_success

def main():
    parser = argparse.ArgumentParser(description="Agentic GraphRAG Test Runner")
    parser.add_argument("--tests", action="store_true", help="Run unit tests")
    parser.add_argument("--integration", action="store_true", help="Run integration tests")
    parser.add_argument("--lint", action="store_true", help="Run linting checks")
    parser.add_argument("--security", action="store_true", help="Run security checks")
    parser.add_argument("--all", action="store_true", help="Run all checks")
    parser.add_argument("--pattern", type=str, help="Test pattern to match")
    parser.add_argument("--coverage", action="store_true", default=True, help="Generate coverage report")
    parser.add_argument("--parallel", action="store_true", help="Run tests in parallel")
    parser.add_argument("--verbose", "-v", action="store_true", default=True, help="Verbose output")
    parser.add_argument("--report", action="store_true", help="Save report to file")
    
    args = parser.parse_args()
    
    # If no specific options, run all
    if not any([args.tests, args.integration, args.lint, args.security]):
        args.all = True
    
    if args.all:
        args.tests = True
        args.integration = True
        args.lint = True
        args.security = True
    
    runner = TestRunner()
    success = runner.run_full_suite(args)
    
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()
