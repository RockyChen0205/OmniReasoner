"""
Purpose: Expose the repository-level evaluation toolkit.

Main logic:
- Hosts benchmark evaluation entry points that do not belong to the data factory
- Keeps the package import lightweight to avoid loading model dependencies in the test environment

Input:
- Python import

Output:
- evalkit package namespace
"""
