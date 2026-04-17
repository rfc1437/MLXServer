import SwiftUI

struct ModelPickerView: View {
    @Environment(ModelManager.self) private var modelManager

    var body: some View {
        Menu {
            ForEach(modelManager.availableModels) { config in
                Button {
                    guard config.id != modelManager.currentModel?.id else { return }
                    Task { await modelManager.loadModel(config) }
                } label: {
                    Label(
                        config.isCurated ? config.displayName : config.repoId,
                        systemImage: config.isLocal ? "checkmark.circle.fill" : "arrow.down.circle"
                    )
                }
            }
        } label: {
            Text(currentModelLabel)
                .lineLimit(1)
                .frame(minWidth: 200)
        }
        .menuStyle(.button)
        .disabled(modelManager.isLoading)
    }

    private var currentModelLabel: String {
        guard let model = modelManager.currentModel else { return "Select Model" }
        return model.isCurated ? model.displayName : model.repoId
    }
}
