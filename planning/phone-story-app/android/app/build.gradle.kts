import java.io.RandomAccessFile
import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
    id("org.jetbrains.kotlin.plugin.serialization")
}

// Big files stay out of the repo. models.properties says where they are on this computer: kokoro, mini, lips and ort.
val places = Properties().apply { rootProject.file("models.properties").takeIf { it.exists() }?.inputStream()?.use { load(it) } }
fun place(name: String) = file(places.getProperty(name) ?: error("models.properties does not say where $name is"))
val shared = rootProject.file("../writer-test")
val made = layout.buildDirectory.dir("made/assets")
val (version, build) = rootProject.file("VERSION").readText().trim().split(" ")
val mark = providers.exec { commandLine("git", "rev-parse", "--short=8", "HEAD") }.standardOutput.asText.map { it.trim() }

android {
    namespace = "com.jbrick2070.storyster"
    compileSdk = 36
    defaultConfig {
        applicationId = "com.jbrick2070.storyster"
        minSdk = 31
        targetSdk = 36
        versionCode = build.toInt()
        versionName = version
        ndk { abiFilters += "arm64-v8a" }
        buildConfigField("String", "MARK", "\"${mark.get()}\"")
    }
    buildFeatures { compose = true; buildConfig = true }
    compileOptions { sourceCompatibility = JavaVersion.VERSION_21; targetCompatibility = JavaVersion.VERSION_21 }
    androidResources { noCompress += listOf("onnx", "bin") }   // so they can be mapped from the app file
    sourceSets["main"].assets.srcDir(made)
    buildTypes {
        debug { applicationIdSuffix = ".test"; isDebuggable = true }
        release { isMinifyEnabled = true; isShrinkResources = true; proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro") }
        create("trial") { initWith(getByName("release")); applicationIdSuffix = ".test"; signingConfig = signingConfigs.getByName("debug"); matchingFallbacks += "release" }   // the store build's code, on a test phone
    }
    testOptions { unitTests.isReturnDefaultValues = true; unitTests.all { it.systemProperty("shared", shared.absolutePath); it.systemProperty("kokoro", places.getProperty("kokoro") ?: ""); it.maxHeapSize = "2g" } }
}
kotlin { compilerOptions { jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_21 } }

/** The same data the iPhone reads, and the models that come inside the app. The Shakespeare text may not be sold, so it stays out. */
val gather by tasks.registering(Sync::class) {
    into(made)
    from(shared) { include("looks.json", "art/**", "banks/banks.json", "banks/*/*.json"); exclude("banks/shakespeare/**", "banks/*/notes.json", "banks/*/cuts_*.json") }
    from(shared.resolve("ios/licenses")) { into("licenses") }
    from(place("kokoro")) { include("model.int8.onnx", "tokens.txt", "lexicon-us-en.txt", "lexicon-gb-en.txt"); into("kokoro") }
    from(place("mini").resolve("m-p1")) { include("model.onnx"); into("mini") }
    from(place("mini")) { include("vocab.json", "palette.bin"); into("mini") }
    from(place("lips")) { include("lipsync_student_offline_int8.onnx", "slaney_mel_fb.bin"); into("lipsync") }
    val voices = place("kokoro").resolve("voices.bin")
    inputs.file(voices)
    doLast {
        // Only the 28 English voices: 510 lengths of 256 numbers each, 4 bytes a number.
        val bytes = ByteArray(28 * 510 * 256 * 4)
        RandomAccessFile(voices, "r").use { it.readFully(bytes) }
        val out = made.get().asFile
        out.resolve("kokoro/voices.bin").writeBytes(bytes)
        val list = out.resolve("banks/banks.json")
        @Suppress("UNCHECKED_CAST") val all = groovy.json.JsonSlurper().parse(list) as MutableMap<String, Any>
        all["banks"] = (all["banks"] as List<*>).filter { (it as Map<*, *>)["id"] != "shakespeare" }
        list.writeText(groovy.json.JsonOutput.toJson(all))
    }
}
tasks.named("preBuild") { dependsOn(gather) }

dependencies {
    implementation(files(places.getProperty("ort") ?: "missing.aar"))
    implementation("com.google.ai.edge.litertlm:litertlm-android:0.21.0")
    implementation(platform("androidx.compose:compose-bom:2026.06.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.activity:activity-compose:1.12.4")
    implementation("androidx.core:core-ktx:1.18.0")
    implementation("androidx.window:window:1.5.0")   // where the fold is
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.13.0")
    testImplementation("junit:junit:4.13.2")
}
