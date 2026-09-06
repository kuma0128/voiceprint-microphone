param(
    [string]$OutputDirectory = (Join-Path $PSScriptRoot '..\artifacts\voice-filter\inputs')
)

# Local Windows speech synthesis. These are synthetic voices, not recordings
# of the user. Enrollment and evaluation use different passages.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$null = New-Item -ItemType Directory -Force -Path $OutputDirectory
$OutputDirectory = (Resolve-Path -LiteralPath $OutputDirectory).Path
$enrollment = @'
This is a recording for testing a voice filter. I am speaking in my normal voice, at a comfortable volume. Today I walked to the station and bought a cup of coffee. The weather was clear, and a gentle breeze came through the open window. Later I called a friend to talk about our plans for the weekend. We discussed the train schedule, a quiet restaurant, and a place to meet in the afternoon. Please keep my voice clear when someone else starts speaking nearby. Numbers, questions, and ordinary sentences should all remain easy to understand. Can you hear the beginning and the end of each sentence? I will continue reading for a little longer to provide a varied recording. A blue notebook is resting on the table beside a small lamp. The next meeting starts at half past nine on Thursday morning.
'@
$heldout = @'
The package arrived this morning, but I have not opened it yet. Could you move the microphone a little closer to the chair? We need to check the sound before starting the next call. My brother left a message about the new bicycle in the garage. There are three green apples and two oranges in the kitchen. When the rain stops, we can walk along the river and take a few photographs. I think the first example sounds clearer than the second one. Please read the final sentence again at your usual speaking speed. We should be able to hear every word, even during a short pause. Tomorrow I will bring the notes that we prepared yesterday.
'@
$other = @'
I am a different speaker, and this voice should be removed from the output. The red car turned left at the next traffic light. Someone is having a conversation in the room beside the microphone. Please do not let this nearby conversation pass through the voice filter. We are planning to visit the library after lunch on Saturday. A small dog was sleeping under the wooden bench. Did you remember to close the door before leaving the house? My train was delayed for twenty minutes, so I decided to call the office. The afternoon class begins at two, and the teacher has already arrived. This passage uses normal speech with different vowels, consonants, and pauses.
'@
$fixtures = @(
    @{ File = 'target_enrollment.wav'; Voice = 'Microsoft David Desktop'; Text = $enrollment },
    @{ File = 'target_heldout.wav'; Voice = 'Microsoft David Desktop'; Text = $heldout },
    @{ File = 'target.wav'; Voice = 'Microsoft David Desktop'; Text = "$enrollment $heldout" },
    @{ File = 'impostor.wav'; Voice = 'Microsoft Mark'; Text = $other }
)
$format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
    16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono
)
foreach ($fixture in $fixtures) {
    $synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
    try {
        $synth.SelectVoice($fixture.Voice)
        $synth.Rate = 0
        $synth.SetOutputToWaveFile((Join-Path $OutputDirectory $fixture.File), $format)
        $synth.Speak($fixture.Text)
    } finally {
        $synth.Dispose()
    }
    Write-Output ("Created {0} with {1}" -f $fixture.File, $fixture.Voice)
}
$fixtures | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $OutputDirectory 'provenance.json') -Encoding utf8
