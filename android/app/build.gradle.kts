plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.mortal"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.mortal"
        minSdk = 24
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"

        // 打 arm64-v8a（真机）+ x86_64（模拟器）：onnxruntime AAR 自带两者 so，
        // Rust JNI 库在 build.sh 里分别交叉编译。
        ndk {
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        compose = true
    }

    // 大模型文件不进压缩，避免二次打包。
    androidResources {
        noCompress += "onnx"
    }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2024.10.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")

    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
}
