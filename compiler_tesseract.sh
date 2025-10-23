#!/bin/bash
# Build Tesseract with runtime optimizations and install to Homebrew location

set -e  # Exit on error

# Request sudo access at the beginning

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Change to the script directory
cd "$SCRIPT_DIR"

echo "=========================================="
echo "Checking Dependencies"
echo "=========================================="

# Check for required tools
MISSING_DEPS=()

if ! command -v cmake &> /dev/null; then
    MISSING_DEPS+=("cmake")
fi

if ! command -v pkg-config &> /dev/null; then
    MISSING_DEPS+=("pkg-config")
fi

if ! command -v brew &> /dev/null; then
    echo "Warning: Homebrew not found. Install from https://brew.sh"
    MISSING_DEPS+=("brew")
fi

# Check for required libraries via Homebrew
REQUIRED_LIBS=("leptonica" "icu4c" "libarchive" "libomp")
for lib in "${REQUIRED_LIBS[@]}"; do
    if ! brew list "$lib" &> /dev/null; then
        MISSING_DEPS+=("$lib")
    fi
done

# Check for curl (can use system curl if Homebrew version not installed)
if ! brew list "curl" &> /dev/null && ! command -v curl &> /dev/null; then
    MISSING_DEPS+=("curl")
fi

# Report missing dependencies
if [ ${#MISSING_DEPS[@]} -ne 0 ]; then
    echo ""
    echo "ERROR: Missing required dependencies:"
    for dep in "${MISSING_DEPS[@]}"; do
        echo "  ✗ $dep"
    done
    echo ""
    echo "Install missing dependencies with:"
    echo "  brew install ${MISSING_DEPS[@]}"
    exit 1
fi

echo "✓ All required dependencies found"
echo "  ✓ cmake"
echo "  ✓ pkg-config"
echo "  ✓ leptonica"
echo "  ✓ icu4c"
echo "  ✓ libarchive"
echo "  ✓ libomp (OpenMP)"
echo "  ✓ curl/libcurl"
echo ""

echo "=========================================="
echo "Building Optimized Tesseract for Runtime"
echo "Working directory: $SCRIPT_DIR"
echo "=========================================="

# Set PKG_CONFIG_PATH to find ICU, LibArchive and other Homebrew packages
export PKG_CONFIG_PATH="/opt/homebrew/opt/icu4c/lib/pkgconfig:/opt/homebrew/opt/libarchive/lib/pkgconfig:/opt/homebrew/lib/pkgconfig:${PKG_CONFIG_PATH}"
echo "PKG_CONFIG_PATH set to: $PKG_CONFIG_PATH"

# Set compiler flags for libomp (keg-only package)
export LDFLAGS="-L/opt/homebrew/opt/libomp/lib"
export CPPFLAGS="-I/opt/homebrew/opt/libomp/include"
echo "OpenMP flags set for libomp"

# Navigate to tesseract source directory
TESSERACT_SOURCE="/Users/jmi/Tesseract-OCR-all-repos/tesseract-official-repo"
cd "$TESSERACT_SOURCE"
echo "Changed to tesseract source: $TESSERACT_SOURCE"

# Clean previous build if it exists
if [ -d "build-openmp-headless" ]; then
    echo "Cleaning previous build directory..."
    rm -rf build-openmp-headless
fi

cmake -B build-openmp-headless \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/opt/homebrew \
  -DCMAKE_C_FLAGS="-Xclang -fopenmp -I/opt/homebrew/opt/libomp/include" \
  -DCMAKE_CXX_FLAGS="-Xclang -fopenmp -I/opt/homebrew/opt/libomp/include" \
  -DCMAKE_EXE_LINKER_FLAGS="-L/opt/homebrew/opt/libomp/lib -lomp" \
  -DCMAKE_MODULE_LINKER_FLAGS="-L/opt/homebrew/opt/libomp/lib -lomp" \
  -DCMAKE_SHARED_LINKER_FLAGS="-L/opt/homebrew/opt/libomp/lib -lomp" \
  -DENABLE_NATIVE=ON \
  -DOPENMP_BUILD=ON \
  -DENABLE_LTO=OFF \
  -DFAST_FLOAT=ON \
  -DGRAPHICS_DISABLED=ON \
  -DBUILD_TRAINING_TOOLS=ON \
  -DENABLE_PRECOMPILED_HEADERS=ON \
  -DENABLE_CCACHE=ON \
  -DINSTALL_CONFIGS=OFF \
  .

echo ""
echo "=========================================="
echo "Compiling with $(sysctl -n hw.ncpu) cores"
echo "=========================================="
cmake --build build-openmp-headless -j$(sysctl -n hw.ncpu)

echo ""
echo "=========================================="
echo "Installing to /opt/homebrew"
echo "=========================================="

# Refresh sudo before installation (compilation may take long time)
sudo -v
sudo cmake --install build-openmp-headless || {
    echo "Warning: Installation completed with some warnings (this is usually safe)"
    # Check if critical files were installed
    if [ ! -f "/opt/homebrew/bin/tesseract" ]; then
        echo "ERROR: tesseract binary not installed!"
        exit 1
    fi
}

echo ""
echo "=========================================="
echo "Build Complete!"
echo "=========================================="
echo "Verifying installation:"
echo ""

which tesseract
which lstmtraining
tesseract --version
