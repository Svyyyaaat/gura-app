plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.orisu.guratts"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.orisu.guratts"
        minSdk = 26
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"

        // Pixel 7 Pro is arm64. Restricting ABIs keeps the APK small.
        ndk {
            abiFilters += "arm64-v8a"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
        debug {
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

    // The Gura model parts are already-compressed ONNX; do not re-compress them
    // so they can be streamed/concatenated cheaply on device.
    androidResources {
        noCompress += listOf("part00", "part01", "part02", "onnx", "bin")
    }

    packaging {
        // onnxruntime-android ships its own libonnxruntime.so; nothing to dedupe
        // here, but keep this guard in case extra native deps are added later.
        jniLibs {
            useLegacyPackaging = false
        }
    }
}

dependencies {
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.constraintlayout:constraintlayout:2.1.4")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.19.2")
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
}
