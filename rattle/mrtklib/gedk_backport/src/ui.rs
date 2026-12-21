use gedk::prelude::*;

pub struct MrtkView {
    pub title: String,
    pub n_amb: usize,
    pub n_states: usize,
    pub ratio: f64,
}

impl MrtkView {
    pub fn new(title: impl Into<String>, n_amb: usize, n_states: usize, ratio: f64) -> Self {
        Self {
            title: title.into(),
            n_amb,
            n_states,
            ratio,
        }
    }
}

impl Render for MrtkView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().child(format!(
            "{} | amb={} states={} ratio={:.2}",
            self.title, self.n_amb, self.n_states, self.ratio
        ))
    }
}
