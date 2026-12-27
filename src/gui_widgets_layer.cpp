#include "gui_widgets_layer.hpp"
#include "neural_population.hpp"
#include "world.hpp"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <imgui.h>
#include <imgui-SFML.h>

#include <SFML/Graphics/RenderWindow.hpp>
#include <SFML/System/Clock.hpp>
#include <SFML/Window/Event.hpp>
#include <SFML/Graphics/CircleShape.hpp>

std::vector<GUIWidgetsLayer::GuiDataStorage*> GUIWidgetsLayer::GuiDataStorage::s_InstanceHandlerVector;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void GUIWidgetsLayer::SetMouseModeString( std::string mode )
{
         if ( mode == "Add Entity" ) { m_MouseMode = MOUSE_MODE_ADD_ENTITY; }
    else if ( mode == "Del Entity" ) { m_MouseMode = MOUSE_MODE_DEL_ENTITY; }
    else if ( mode == "Sel Entity" ) { m_MouseMode = MOUSE_MODE_SEL_ENTITY; }
    else if ( mode == "Add Line"   ) { m_MouseMode = MOUSE_MODE_ADD_LINE; }
    else if ( mode == "Edit World" ) { m_MouseMode = MOUSE_MODE_EDIT_WORLD; }
    else if ( mode == "Add Energy" ) { m_MouseMode = MOUSE_MODE_ADD_ENERGY; }
    else if ( mode == "Add Zone" ) { m_MouseMode = MOUSE_MODE_ADD_ZONE; }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
std::string GUIWidgetsLayer::GetMouseModeString()
{
    switch ( m_MouseMode )
    {
        case MOUSE_MODE_ADD_ENTITY: return "Add Entity";
        case MOUSE_MODE_DEL_ENTITY: return "Del Entity";
        case MOUSE_MODE_SEL_ENTITY: return "Sel Entity";
        case MOUSE_MODE_ADD_LINE:   return "Add Line";
        case MOUSE_MODE_EDIT_WORLD: return "Edit World";
        case MOUSE_MODE_ADD_ENERGY: return "Add Energy";
        case MOUSE_MODE_ADD_ZONE: return "Add Zone";
        default: return "unknown";
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void GUIWidgetsLayer::SetMouseModeId( int mode )
{
    m_MouseMode = mode;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
int GUIWidgetsLayer::GetMouseModeId()
{
    return m_MouseMode;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
GUIWidgetsLayer::GUIWidgetsLayer(sf::RenderWindow& window, ObjectNode& parent, const std::string& configFile) :
    m_window(window),
    m_GuiConsoleDataStorage("console"),
    m_MouseMode(MOUSE_MODE_SEL_ENTITY),
    m_mouseCapturedByGui(false),
    m_ConsoleWidgetOpen(true),
    m_PropertyEditorOpen(true),
    m_AnnViewerWidgetOpen(true),
    m_GenomeWidgetOpen(true),
    m_RankingWidgetOpen(true),
    m_VisionViewerWidgetOpen(true),
    m_InformationWidgetOpen(true),
    m_ToolboxOpen(true),
    m_ConsoleWidget(parent),
    m_RankingWidget(window),
    m_InformationWidget(window)
{
    if (ImGui::SFML::Init(m_window))
    {
        GuiDataStorage::Init(ImGui::GetCurrentContext());

        // Change imgui config file
        ImGuiIO& IOS = ImGui::GetIO();
        IOS.IniFilename = configFile.c_str();

        if (IOS.IniFilename)
        {
            ImGui::LoadIniSettingsFromDisk(IOS.IniFilename);
        }

        m_ConsoleWidget.Load(m_GuiConsoleDataStorage);
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
GUIWidgetsLayer::~GUIWidgetsLayer()
{
    m_ConsoleWidget.Save(m_GuiConsoleDataStorage);
    ImGui::SFML::Shutdown();
}

/*****************************************************************************/
/**
  * @brief Button selecting a mouse mode, the active one is highlighted
 **
******************************************************************************/
void GUIWidgetsLayer::ToolButton( const char* label, const int mode, const char* help )
{
    const bool active = (m_MouseMode == mode);

    if (active)
    {
        ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
    }

    if (ImGui::Button(label, ImVec2(90.0F, 0.0F)))
    {
        m_MouseMode = mode;
    }

    if (active)
    {
        ImGui::PopStyleColor();
    }

    if (ImGui::IsItemHovered())
    {
        ImGui::SetTooltip("%s", help);
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void GUIWidgetsLayer::DrawToolbox()
{
    ImGui::SetNextWindowSize(ImVec2(110.0F, 0.0F), ImGuiCond_FirstUseEver);

    if (ImGui::Begin("Toolbox", &m_ToolboxOpen, ImGuiWindowFlags_AlwaysAutoResize))
    {
        ToolButton("Edit"      , MOUSE_MODE_EDIT_WORLD, "Select and drag creatures, lines and energy sources.\nDelete removes, Esc deselects.");
        ToolButton("Add Node"  , MOUSE_MODE_ADD_ENTITY, "Click to add a creature.");
        ToolButton("Add Line"  , MOUSE_MODE_ADD_LINE  , "Click the start point, then click the end point to add a wall.");
        ToolButton("Add Energy", MOUSE_MODE_ADD_ENERGY, "Click to place an energy source.");
        ToolButton("Add Zone"  , MOUSE_MODE_ADD_ZONE  , "Click to place a level 1 zone square.\nEdit mode: drag its corners, Ctrl+click an edge adds a corner,\nDelete removes the selected corner (or the zone picked by its edge).\nLevel in the property editor.");

        ImGui::Separator();

        static const char* SPEED_NAMES[] = { "Pause", "1x", "2x", "4x", "8x", "Max" };
        ImGui::PushItemWidth(90.0F);
        ImGui::Combo("##Speed", &m_SimulationSpeedIndex, SPEED_NAMES, IM_ARRAYSIZE(SPEED_NAMES));
        ImGui::PopItemWidth();
        if (ImGui::IsItemHovered())
        {
            ImGui::SetTooltip("Simulation speed, 1x = 60 steps per second\nMax = as many steps as the computer manages");
        }

        ImGui::Text("%.0f steps/s", m_StepsPerSecond);
        ImGui::Text("%.1fx real time", m_RealTimeFactor);

        DrawBackendState();

        ImGui::Separator();

        if (ImGui::Button("Export best", ImVec2(90.0F, 0.0F)))
        {
            m_ExportRequest = EXPORT_BEST;
        }
        if (ImGui::IsItemHovered())
        {
            ImGui::SetTooltip("Brain of the fittest creature so far (alive or dead)\nto a .snnb file in the export folder");
        }

        if (ImGui::Button("Export sel.", ImVec2(90.0F, 0.0F)))
        {
            m_ExportRequest = EXPORT_SELECTED;
        }
        if (ImGui::IsItemHovered())
        {
            ImGui::SetTooltip("Brain of the selected creature\nto a .snnb file in the export folder");
        }

        if (m_ExportResult.empty() == false)
        {
            ImGui::TextUnformatted(m_ExportResult.c_str());
        }

        ImGui::Separator();

        if (ImGui::Button("World", ImVec2(90.0F, 0.0F)) && smart_ptr_isValid(m_WorldObject))
        {
            m_PropertyEditorWidget.SetObject(m_WorldObject);
            m_PropertyEditorOpen = true;
        }
        if (ImGui::IsItemHovered())
        {
            ImGui::SetTooltip("World settings in the property editor:\nscent, zones (food, hazards), debug probe");
        }
    }
    ImGui::End();
}

/*****************************************************************************/
/**
  * @brief Where the brains run, red when the CUDA library must be rebuilt
 **
******************************************************************************/
void GUIWidgetsLayer::DrawBackendState()
{
    static const ImVec4 COLOR_GPU     ( 0.40F, 0.90F, 0.40F, 1.00F );
    static const ImVec4 COLOR_CPU     ( 0.90F, 0.80F, 0.30F, 1.00F );
    static const ImVec4 COLOR_OUTDATED( 1.00F, 0.35F, 0.35F, 1.00F );

    const NeuralPopulation& population = NeuralPopulation::Instance();

    switch (population.GetBackendState())
    {
        case NeuralPopulation::BackendState::GPU:
            ImGui::TextColored(COLOR_GPU, "Brain: GPU");
            break;
        case NeuralPopulation::BackendState::CPU:
            ImGui::TextColored(COLOR_CPU, "Brain: CPU");
            break;
        case NeuralPopulation::BackendState::CPU_OUTDATED:
            ImGui::TextColored(COLOR_OUTDATED, "Brain: CPU");
            ImGui::TextColored(COLOR_OUTDATED, "GPU DLL outdated");
            break;
        case NeuralPopulation::BackendState::NONE:
        default:
            ImGui::TextColored(COLOR_OUTDATED, "Brain: none");
            break;
    }

    if (ImGui::IsItemHovered())
    {
        if (population.GetBackendState() == NeuralPopulation::BackendState::CPU_OUTDATED)
        {
            ImGui::SetTooltip("%s\nRebuild the snn_cuda target, then rebuild the application", population.GetBackendName());
        }
        else
        {
            ImGui::SetTooltip("%s", population.GetBackendName());
        }
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
GUIWidgetsLayer::ExportRequest GUIWidgetsLayer::TakeExportRequest()
{
    const ExportRequest request = m_ExportRequest;
    m_ExportRequest = EXPORT_NONE;
    return request;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void GUIWidgetsLayer::SetExportResult( const std::string& text )
{
    m_ExportResult = text;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
int GUIWidgetsLayer::GetSimulationSpeed() const
{
    const int count = (int)(sizeof(SIMULATION_SPEEDS) / sizeof(SIMULATION_SPEEDS[0]));
    return SIMULATION_SPEEDS[std::clamp(m_SimulationSpeedIndex, 0, count - 1)];
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void GUIWidgetsLayer::SetSimulationStats( const float stepsPerSecond, const float realTimeFactor )
{
    m_StepsPerSecond = stepsPerSecond;
    m_RealTimeFactor = realTimeFactor;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool GUIWidgetsLayer::MouseOnGui()
{
    return m_mouseCapturedByGui;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void GUIWidgetsLayer::HandleEvent(const std::optional<sf::Event>& event)
{
    if (event.has_value())
    {
        ImGui::SFML::ProcessEvent(m_window, event.value());
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void GUIWidgetsLayer::Draw()
{
    ImGui::SFML::Update( m_window, m_deltaClock.restart() );

    if (ImGui::BeginMainMenuBar())
    {
        if (ImGui::BeginMenu("File"))
        {
            if (ImGui::MenuItem("Load")) {}
            if (ImGui::MenuItem("Save")) {}
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("Mode"))
        {
            if (ImGui::MenuItem("Sel Entity", NULL, (m_MouseMode == MOUSE_MODE_SEL_ENTITY ? true : false) )) { m_MouseMode = MOUSE_MODE_SEL_ENTITY; }
            if (ImGui::MenuItem("Del Entity", NULL, (m_MouseMode == MOUSE_MODE_DEL_ENTITY ? true : false) )) { m_MouseMode = MOUSE_MODE_DEL_ENTITY; }
            if (ImGui::MenuItem("Add Entity", NULL, (m_MouseMode == MOUSE_MODE_ADD_ENTITY ? true : false) )) { m_MouseMode = MOUSE_MODE_ADD_ENTITY; }
            if (ImGui::MenuItem("Add Line"  , NULL, (m_MouseMode == MOUSE_MODE_ADD_LINE   ? true : false) )) { m_MouseMode = MOUSE_MODE_ADD_LINE;   }
            ImGui::Separator();
            if (ImGui::MenuItem("Edit World", NULL, (m_MouseMode == MOUSE_MODE_EDIT_WORLD ? true : false) )) { m_MouseMode = MOUSE_MODE_EDIT_WORLD; }
            if (ImGui::MenuItem("Add Energy", NULL, (m_MouseMode == MOUSE_MODE_ADD_ENERGY ? true : false) )) { m_MouseMode = MOUSE_MODE_ADD_ENERGY; }
            if (ImGui::MenuItem("Add Zone", NULL, (m_MouseMode == MOUSE_MODE_ADD_ZONE ? true : false) )) { m_MouseMode = MOUSE_MODE_ADD_ZONE; }
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("Edit"))
        {
            if (ImGui::MenuItem("Undo", "CTRL+Z")) {}
            if (ImGui::MenuItem("Redo", "CTRL+Y", false, false)) {}  // Disabled item
            ImGui::Separator();
            if (ImGui::MenuItem("Cut", "CTRL+X")) {}
            if (ImGui::MenuItem("Copy", "CTRL+C")) {}
            if (ImGui::MenuItem("Paste", "CTRL+V")) {}
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("View"))
        {
            // World views, stored with the world settings
            World* world = dynamic_cast<World*>( smart_ptr_getRaw( m_WorldObject ) );

            if ((World*)nullptr != world)
            {
                if (ImGui::MenuItem("Scent map"    , NULL, (bool)world->DrawScentMap    )) { world->DrawScentMap     = !(bool)world->DrawScentMap;     }
                if (ImGui::MenuItem("Scent sensors", NULL, (bool)world->DrawScentSensors)) { world->DrawScentSensors = !(bool)world->DrawScentSensors; }
            }
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("Window"))
        {
            if (ImGui::MenuItem("Console", NULL, m_ConsoleWidgetOpen)) { if( m_ConsoleWidgetOpen ) m_ConsoleWidgetOpen = false; else m_ConsoleWidgetOpen = true; }
            if (ImGui::MenuItem("PropertyEditor", NULL, m_PropertyEditorOpen)) { if( m_PropertyEditorOpen ) m_PropertyEditorOpen = false; else m_PropertyEditorOpen = true; }
            if (ImGui::MenuItem("AnnViewer", NULL, m_AnnViewerWidgetOpen)) { if( m_AnnViewerWidgetOpen ) m_AnnViewerWidgetOpen = false; else m_AnnViewerWidgetOpen = true; }
            if (ImGui::MenuItem("Genome", NULL, m_GenomeWidgetOpen)) { m_GenomeWidgetOpen = !m_GenomeWidgetOpen; }
            if (ImGui::MenuItem("Ranking", NULL, m_RankingWidgetOpen)) { m_RankingWidgetOpen = !m_RankingWidgetOpen; }
            if (ImGui::MenuItem("Informations", NULL, m_InformationWidgetOpen)) { if( m_InformationWidgetOpen ) m_InformationWidgetOpen = false; else m_InformationWidgetOpen = true; }
            if (ImGui::MenuItem("Toolbox", NULL, m_ToolboxOpen)) { m_ToolboxOpen = !m_ToolboxOpen; }
            ImGui::EndMenu();
        }
        ImGui::EndMainMenuBar();
    }

    if (m_ToolboxOpen == true)
    {
        DrawToolbox();
    }

    if (m_InformationWidgetOpen == true)
    {
        m_InformationWidget.Draw("Information", &m_InformationWidgetOpen);
    }

    if (m_ConsoleWidgetOpen == true)
    {
        m_ConsoleWidget.Draw("Console", &m_ConsoleWidgetOpen);
    }

    if (m_PropertyEditorOpen == true)
    {
        m_PropertyEditorWidget.Draw("Property Editor", &m_PropertyEditorOpen);
    }

    if (m_AnnViewerWidgetOpen == true)
    {
        m_AnnViewerWidget.Draw("Ann Viewer", &m_AnnViewerWidgetOpen);
    }

    if (m_GenomeWidgetOpen == true)
    {
        m_GenomeWidget.Draw("Genome", &m_GenomeWidgetOpen);
    }

    if (m_RankingWidgetOpen == true)
    {
        m_RankingWidget.Draw("Ranking", &m_RankingWidgetOpen);
    }

    if (m_VisionViewerWidgetOpen == true)
    {
        m_VisionViewerWidget.Draw("Vision Viewer", &m_VisionViewerWidgetOpen);
    }

    ImGui::SFML::Render(m_window);

    ImGuiIO& IOS = ImGui::GetIO();

    m_mouseCapturedByGui = IOS.WantCaptureMouse;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void GUIWidgetsLayer::AddGuiRegion(int x, int y, int w, int h)
{
    sf::Rect<int> rec({x, y}, {w, h});
    m_guiRegions.push_back(rec);
}
