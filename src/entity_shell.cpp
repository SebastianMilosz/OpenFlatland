#include "entity_shell.hpp"

#include <utilities/LoggerUtilities.h>
#include <utilities/TextUtilities.h>
#include <utilities/MathUtilities.h>

#include "font_factory.hpp"

#include <algorithm>

using namespace codeframe;

const sf::Color EntityShell::PREDATOR_COLOR = sf::Color(190, 0, 60);

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EntityShell::EntityShell(const std::string& name, int x, int y) :
    PhysicsBody( name, nullptr ),
    X       ( this, "X"       , 0    , cPropertyInfo().Kind( KIND_NUMBER ).Description("Xpos"), std::bind(&EntityShell::GetX, this) ),
    Y       ( this, "Y"       , 0    , cPropertyInfo().Kind( KIND_NUMBER ).Description("Ypos"), std::bind(&EntityShell::GetY, this) ),
    Rotation( this, "R"       , 0.0F , cPropertyInfo().Kind( KIND_REAL   ).Description("Rotation"),
             std::bind(&EntityShell::GetRotation, this),
             std::bind(&EntityShell::SetRotation, this,
             std::placeholders::_1) ),
    Name    ( this, "Name"    , ""   , cPropertyInfo().Kind( KIND_TEXT   ).Description("Name") ),
    Density ( this, "Density" , 1.F  , cPropertyInfo().Kind( KIND_REAL   ).Description("Density") ),
    Friction( this, "Friction", 0.7F , cPropertyInfo().Kind( KIND_REAL   ).Description("Friction") ),
    m_zeroVector( 0.0F, 0.0F ),
    m_triangle( sDescriptor::PIXELS_IN_METER * 0.5f, 3 ),
    m_vision( this ),
    m_motion( this ),
    m_energy( this ),
    m_curX(0),
    m_curY(0),
    m_curR(0.0F)
{
    b2CircleShape* shape =  new b2CircleShape();
    shape->m_p.Set(0, 0);
    shape->m_radius = 15.0f/sDescriptor::PIXELS_IN_METER;

    GetDescriptor().Shape = shape;
    GetDescriptor().BodyDef.position = b2Vec2(
                                              (float)x/sDescriptor::PIXELS_IN_METER,
                                              (float)y/sDescriptor::PIXELS_IN_METER
                                             );
    GetDescriptor().BodyDef.type = b2_dynamicBody;
    GetDescriptor().BodyDef.userData    = (void*)this;
    GetDescriptor().FixtureDef.density  = (float)Density;
    GetDescriptor().FixtureDef.friction = (float)Friction;
    GetDescriptor().FixtureDef.shape    = GetDescriptor().Shape;
    GetDescriptor().Color               = sf::Color::Blue;

    m_triangle.setOutlineThickness(1);
    m_triangle.setOrigin({12.5F, 12.5F});
    m_triangle.setFillColor(sf::Color::Transparent);

    Selection().signalSelectionChanged.connect(this, &EntityShell::slotSelectionChanged);
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityShell::slotSelectionChanged(smart_ptr<ObjectNode>)
{
    // Fill shows the energy level, selection is marked by the outline
    if (Selection().IsSelected() == true)
    {
        m_triangle.setOutlineColor(sf::Color::Yellow);
        m_triangle.setOutlineThickness(2.5F);
    }
    else
    {
        m_triangle.setOutlineColor(sf::Color::White);
        m_triangle.setOutlineThickness(1.0F);
    }
}

/*****************************************************************************/
/**
  * @brief Red when empty, yellow at half, green when full
 **
******************************************************************************/
sf::Color EntityShell::EnergyColor(const float fill)
{
    const float f = std::clamp(fill, 0.0F, 1.0F);

    const uint8_t red   = static_cast<uint8_t>(255.0F * std::min(1.0F, 2.0F * (1.0F - f)));
    const uint8_t green = static_cast<uint8_t>(255.0F * std::min(1.0F, 2.0F * f));

    return sf::Color(red, green, 0U, ENERGY_FILL_ALPHA);
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EntityShell::EntityShell(const EntityShell& other) :
    PhysicsBody( other ),
    X       ( other.X ),
    Y       ( other.Y ),
    Rotation( other.Rotation ),
    Name    ( other.Name ),
    Density ( other.Density ),
    Friction( other.Friction ),
    m_vision( other.m_vision ),
    m_motion( other.m_motion ),
    m_energy( other.m_energy )
{
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EntityShell& EntityShell::operator=(const EntityShell& rhs)
{
    PhysicsBody::operator = (rhs);

    //assignment operator
    return *this;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityShell::draw(sf::RenderTarget& target, sf::RenderStates states) const
{
    target.draw(m_vision);
    target.draw(m_motion);
    target.draw(m_triangle);

    // Predator: a red ring around the body
    if ((bool)m_energy.Predator.GetConstValue() == true)
    {
        static constexpr float RING_RADIUS = 18.0F;

        sf::CircleShape ring(RING_RADIUS);
        ring.setOrigin({RING_RADIUS, RING_RADIUS});
        ring.setPosition(m_triangle.getPosition());
        ring.setFillColor(sf::Color::Transparent);
        ring.setOutlineColor(sf::Color(255, 40, 40));
        ring.setOutlineThickness(2.5F);
        target.draw(ring, states);
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityShell::synchronize(b2Body& body)
{
    float xpos(body.GetPosition().x * sDescriptor::PIXELS_IN_METER);
    float ypos(body.GetPosition().y * sDescriptor::PIXELS_IN_METER);
    float rot (body.GetAngle() * 180.0F/b2_pi);

    m_vision.setPosition({xpos, ypos});
    m_vision.setRotation(sf::degrees(rot));

    m_triangle.setPosition({xpos, ypos});
    m_triangle.setRotation(sf::degrees(rot));

    m_motion.SetPain(m_energy.GetPain()); // pain sensed in the last step
    m_motion.synchronize(body);
    m_energy.synchronize(body);

    m_triangle.setFillColor(EnergyColor(m_energy.GetFill()));

    // Seen by the others: a predator is red purple (a danger signal of about 0.5), the rest blue
    SetColor(((bool)m_energy.Predator == true) ? PREDATOR_COLOR : sf::Color::Blue);
}

/*****************************************************************************/
/**
  * @brief Return X coordinates in pixels
 **
******************************************************************************/
const int& EntityShell::GetX()
{
    if ( (b2Body*)nullptr != GetDescriptor().Body )
    {
        m_curX = GetDescriptor().Body->GetPosition().x * sDescriptor::PIXELS_IN_METER;
    }
    return m_curX;
}

/*****************************************************************************/
/**
  * @brief Return X coordinates in meters
 **
******************************************************************************/
float EntityShell::GetPhysicalX()
{
    if ( (b2Body*)nullptr == GetDescriptor().Body )
    {
        return 0.0F;
    }

    return GetDescriptor().Body->GetPosition().x;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityShell::SetX(int val)
{
    //m_x = val;
}

/*****************************************************************************/
/**
  * @brief Return Y coordinates in pixels
 **
******************************************************************************/
const int& EntityShell::GetY()
{
    if ( (b2Body*)nullptr != GetDescriptor().Body )
    {
        m_curY = GetDescriptor().Body->GetPosition().y * sDescriptor::PIXELS_IN_METER;
    }
    return m_curY;
}

/*****************************************************************************/
/**
  * @brief Return Y coordinates in meters
 **
******************************************************************************/
float EntityShell::GetPhysicalY()
{
    if ( (b2Body*)nullptr == GetDescriptor().Body )
    {
        return 0.0F;
    }

    return GetDescriptor().Body->GetPosition().y;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityShell::SetY(int val)
{
    //m_y = val;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
const float& EntityShell::GetRotation()
{
    b2Body* body = GetDescriptor().Body;

    if ( (b2Body*)nullptr != body )
    {
        static const float pi = 3.141592654F;

        m_curR = utilities::math::ConstrainAngle( body->GetAngle() * (180.0/pi) );
    }
    return m_curR;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityShell::SetRotation( float rotation )
{
    b2Body* body = GetDescriptor().Body;

    if ( (b2Body*)nullptr != body )
    {
        static const float pi = 3.141592654F;

        float angleToSet( rotation / (180.0/pi) );

        body->SetTransform( body->GetPosition(), angleToSet );
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
const b2Vec2& EntityShell::GetPhysicalPoint()
{
    if ( (b2Body*)nullptr == GetDescriptor().Body )
    {
        return m_zeroVector;
    }

    return GetDescriptor().Body->GetPosition();
}
