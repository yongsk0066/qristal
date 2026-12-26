plugins {
    `maven-publish`
    id("com.android.library") version "8.7.3"
    id("org.jetbrains.kotlin.android") version "2.1.0"
}

group = "dev.qristal"
version = "0.6.0"

android {
    namespace = "dev.qristal.android"
    compileSdk = 35

    buildFeatures { buildConfig = true }
    defaultConfig {
        buildConfigField("String", "QRISTAL_VERSION", "\"" + project.version + "\"")
        minSdk = 24
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        consumerProguardFiles("consumer-rules.pro")

        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64")
        }
        externalNativeBuild {
            cmake {
                arguments += listOf(
                    "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON",
                    "-DQRISTAL_REPO_ROOT=${rootProject.projectDir.parentFile.parentFile.absolutePath}"
                )
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    publishing { singleVariant("release") { withSourcesJar() } }

    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
    }
}

dependencies {
    implementation("androidx.annotation:annotation:1.9.1")
    compileOnly("androidx.camera:camera-core:1.4.1")
    testImplementation("junit:junit:4.13.2")
}

val repoRoot = projectDir.resolve("../..").canonicalFile
// Independent development AARs for observation experiments. The
// normal release keeps the reference order and the same wire contract.
val railObservation = providers.gradleProperty("qristalRailObservation")
    .map { it.toBooleanStrict() }.orElse(false)
val pairObservation = providers.gradleProperty("qristalPairObservation")
    .map { it.toBooleanStrict() }.orElse(false)
val learnedLattice = providers.gradleProperty("qristalLearnedLattice")
    .map { it.toBooleanStrict() }.orElse(false)
// Keep developer paths out of panic locations in the distributed native library.
val rustSysroot = providers.exec {
    workingDir(repoRoot)
    commandLine("rustc", "--print", "sysroot")
}.standardOutput.asText.map { it.trim() }
val rustFlags = providers.environmentVariable("CARGO_ENCODED_RUSTFLAGS").orElse(
    providers.environmentVariable("RUSTFLAGS").map { it.split(' ').filter(String::isNotBlank).joinToString("\u001f") }
).orElse("")
val nativeArchives = listOf("aarch64-linux-android", "armv7-linux-androideabi", "x86_64-linux-android").map { triple ->
    tasks.register<Exec>("buildRust" + triple.split('-').joinToString("") { it.replaceFirstChar(Char::uppercase) }) {
        workingDir(repoRoot)
        // The imported static library and Gradle outputs must reference this same build.
        environment("CARGO_TARGET_DIR", repoRoot.resolve("target").absolutePath)
        val flags = listOf(rustFlags.get(), "--remap-path-prefix=$repoRoot=/qristal",
            "--remap-path-prefix=${rustSysroot.get()}=/rust").filter(String::isNotEmpty).joinToString("\u001f")
        environment("CARGO_ENCODED_RUSTFLAGS", flags)
        inputs.property("rustFlags", flags)
        inputs.property("qristalLearnedLattice", learnedLattice)
        inputs.property("qristalPairObservation", pairObservation)
        inputs.property("qristalRailObservation", railObservation)
        inputs.files(fileTree(repoRoot.resolve("crates")) { include("**/src/**", "**/Cargo.toml", "**/build.rs") })
        inputs.files(repoRoot.resolve("Cargo.toml"), repoRoot.resolve("Cargo.lock"))
        outputs.file(repoRoot.resolve("target/$triple/release/libqristal_ffi.a"))
        commandLine("cargo", "rustc", "--locked", "--release", "-p", "qristal-ffi",
                    "--target", triple, "--crate-type", "staticlib")
        if (learnedLattice.get()) args("--features", "learned-lattice")
        if (pairObservation.get()) args("--features", "pair-observation")
        if (railObservation.get()) args("--features", "rail-observation")
    }
}
tasks.matching { it.name.startsWith("configureCMake") || it.name.startsWith("buildCMake") }.configureEach {
    dependsOn(nativeArchives)
}
afterEvaluate {
    publishing.publications.create<MavenPublication>("release") {
        artifactId = "qristal-android"
        from(components["release"])
    }
}
