package com.jbrick2070.storyster

import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import com.jbrick2070.storyster.ui.Storyster
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(SystemBarStyle.dark(0), SystemBarStyle.dark(0))
        val app = application as App
        app.models   // finds out what is on the phone
        setContent { Storyster(app) }
        app.scope.launch { app.reports.send() }
        app.recheck()
        if (BuildConfig.APPLICATION_ID.endsWith(".test") && savedInstanceState == null) intent.getStringExtra("bank")?.let { id -> app.banks.bank(id)?.let { app.studio.start(it, intent.getStringExtra("choice") ?: app.banks.offers(it)[0].id) } }   // for tests
        if (BuildConfig.APPLICATION_ID.endsWith(".test") && savedInstanceState == null) intent.getStringExtra("safety")?.let { Trials.safety(app, it) }
    }
    override fun onNewIntent(intent: Intent) { super.onNewIntent(intent); setIntent(intent) }
}
