plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.jarvis.comilla"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.jarvis.comilla"
        minSdk = 26
        targetSdk = 34
        versionCode = 2
        versionName = "0.2.0"

        ndk {
            // S25 Ultra and current phones are arm64-only.
            abiFilters += "arm64-v8a"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    // Keep the ONNX model out of the APK; it is loaded from app files at runtime.
    androidResources {
        noCompress += "onnx"
    }

    packaging {
        resources {
            excludes += setOf("META-INF/*.version")
        }
        jniLibs {
            // onnxruntime-android ships per-ABI native libs; keep all.
            useLegacyPackaging = false
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.constraintlayout:constraintlayout:2.1.4")
    implementation("androidx.lifecycle:lifecycle-service:2.8.6")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")

    // Camera (1.5.x: setPhysicalCameraId for per-lens selection; needs compileSdk 35 / AGP 8.6+)
    implementation("androidx.camera:camera-core:1.5.0")
    implementation("androidx.camera:camera-camera2:1.5.0")
    implementation("androidx.camera:camera-lifecycle:1.5.0")
    implementation("androidx.camera:camera-view:1.5.0")

    // Face landmarks
    implementation("com.google.mediapipe:tasks-vision:0.10.35")

    // Inference
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")

    // JVM parity tests against the Python reference (export/dump_parity.py)
    testImplementation("junit:junit:4.13.2")
}