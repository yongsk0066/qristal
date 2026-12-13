plugins {
    id("com.android.application") version "8.7.3"
    id("org.jetbrains.kotlin.android") version "2.1.0"
    id("org.jetbrains.kotlin.plugin.compose") version "2.1.0"
}

val sdkArchive = file("../../packages/android/build/outputs/aar/qristal-android-release.aar")
val sdkRevision = providers.gradleProperty("sdkRevision").getOrElse("local")

val observation = providers.gradleProperty("observation").getOrElse("DEFAULT")
require(observation in setOf("DEFAULT", "ANALYTIC", "LEARNED", "ADAPTIVE"))

android {
    namespace = "dev.qristal.field"
    compileSdk = 35
    defaultConfig {
        applicationId = "dev.qristal.field"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        minSdk = 24
        targetSdk = 35
        buildConfigField("String", "OBSERVATION", "\"" + observation + "\"")
        versionCode = 2
        versionName = "0.2.0"
        buildConfigField("String", "SDK_REVISION", "\"" + sdkRevision + "\"")
    }
    buildFeatures { compose = true; buildConfig = true }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}

dependencies {
    implementation(files(sdkArchive))
    implementation(platform("androidx.compose:compose-bom:2024.12.01"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.activity:activity-compose:1.10.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-ktx:2.8.7")
    implementation("androidx.camera:camera-core:1.4.1")
    implementation("androidx.camera:camera-camera2:1.4.1")
    implementation("androidx.camera:camera-lifecycle:1.4.1")
    implementation("androidx.camera:camera-view:1.4.1")
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("junit:junit:4.13.2")
}
